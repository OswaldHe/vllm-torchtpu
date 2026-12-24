# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""sim_ttt.py's fast-weight modes (W, Wc) on one TPU chip: the same dump,
placement, labels and update rules, as a `lax.scan` over a task's steps.

Usage: SIM_TASKS=codex,jsonx,code,write SIM_MODES=MODE:LR:SCOPE[,...] python -I sim_ttt_tpu.py DUMP TAG HEAD.pt
  SCOPE: request (W reset at each request), global (one W per task) or
  stream (one W across the tasks, in their order).
Prints sim_ttt.py's table: the expected accepted drafts of 7 by request
quarter, base and with W.
"""

import os
import sys
import time

import jax
import jax.numpy as jnp
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = open(os.path.join(HERE, "sim_ttt.py")).read()
# Placement and data loading: sim_ttt.py up to its simulation loop.
MODES_ARG = os.environ["SIM_MODES"]
g = {"__name__": "sim"}
exec(compile(SRC[: SRC.index("def run(")], "sim_ttt.py", "exec"), g)
lines, records, req, nxt, hid, E_t = g["lines"], g["records"], g["req"], g["nxt"], g["hid"], g["E"]
TASKS, D, H, SHARDS = g["TASKS"], g["D"], g["H"], g["SHARDS"]

dev = jax.devices()[0]
E = jax.device_put(jnp.asarray(E_t.numpy(), dtype=jnp.float32), dev)  # [V, H]
V = E.shape[0]
SHARD = -(-V // SHARDS)
HI = jax.lax.Precision.HIGHEST


def task_arrays(task):
    rows = [i for i in range(len(lines)) if req[i] is not None and records[req[i]][0] == task]
    reqs = sorted({req[i] for i in rows})
    quarter = {r: min(3, 4 * k // len(reqs)) for k, r in enumerate(reqs)}
    hs, ys, valid, revealed, reset, qs = [], [], [], [], [], []
    last = None
    for i in rows:
        r = req[i]
        new = r != last
        last = r
        full, a = records[r][1], int(lines[i][1])
        n = min(D, len(full) - a - 1)
        if n <= 0:
            continue
        hs.append(hid[i])
        y = np.zeros(D, np.int32)
        y[:n] = full[a + 1 : a + 1 + n]
        ys.append(y)
        k = np.arange(D)
        valid.append(k < n)
        limit = nxt[i] if nxt[i] is not None else a + n
        revealed.append((k < n) & (k + a + 1 <= limit))
        reset.append(new)
        qs.append(quarter[r])
    h = np.stack(hs).astype(np.int16)  # bf16 bits
    return (
        jnp.asarray(h).view(jnp.bfloat16),
        jnp.asarray(np.stack(ys)),
        jnp.asarray(np.stack(valid)),
        jnp.asarray(np.stack(revealed)),
        jnp.asarray(np.array(reset)),
        jnp.asarray(np.array(qs, np.int32)),
    )


def make_scan(mode, lr, scope):
    def step(carry, x, E):
        W, hit, tot = carry
        h, y, valid, revealed, reset, q = x
        h = h.astype(jnp.float32)
        if scope == "request":
            W = jnp.where(reset, 0.0, W)
        base = jnp.dot(h, E.T, precision=HI)
        own = base.argmax(-1)
        ok = (own == y).astype(jnp.float32)
        right = jnp.cumprod(jnp.concatenate([jnp.ones(1), ok[:-1]])) > 0
        right = right & valid
        hc = h + jnp.dot(h, W.T, precision=HI)
        logits = jnp.dot(hc, E.T, precision=HI)
        pred = logits.argmax(-1)
        qh = jax.nn.one_hot(q, 4)  # [4]
        r = right.astype(jnp.float32)
        hit = hit + jnp.stack([qh[:, None] * (r * ok)[None], qh[:, None] * (r * (pred == y))[None]])
        tot = tot + qh[:, None] * r[None]
        m = (right & revealed).astype(jnp.float32)
        if mode == "W":
            p = jax.nn.softmax(logits, -1)
            gr = jnp.dot(p, E, precision=HI) - E[y]
        else:  # Wc: each vocabulary shard's best token and the truth
            per = jnp.pad(logits, ((0, 0), (0, SHARD * SHARDS - V)), constant_values=-1e9)
            best = per.reshape(D, SHARDS, SHARD).argmax(-1) + jnp.arange(SHARDS) * SHARD
            cand = jnp.concatenate([best, y[:, None]], 1)  # [D, 9]
            lc = jnp.take_along_axis(logits, cand, 1)
            dup = (best == y[:, None]).any(1)
            lc = lc.at[:, -1].set(jnp.where(dup, -1e9, lc[:, -1]))
            pc = jax.nn.softmax(lc, -1)
            gr = (pc[..., None] * E[cand]).sum(1) - E[y]
        hn = h / (h * h).sum(-1, keepdims=True)
        W = W - lr * jnp.dot((gr * m[:, None]).T, hn, precision=HI)
        return (W, hit, tot), None

    @jax.jit
    def run(W, xs, E):
        (W, hit, tot), _ = jax.lax.scan(
            lambda c, x: step(c, x, E), (W, jnp.zeros((2, 4, D)), jnp.zeros((4, D))), xs
        )
        return W, hit, tot

    return run


def expected(acc):
    return float(np.cumprod(acc).sum())


data = {t: task_arrays(t) for t in TASKS}
for spec in MODES_ARG.split(","):
    mode, lr, scope = spec.split(":")
    run = make_scan(mode, float(lr), scope)
    W = jnp.zeros((H, H), jnp.float32)
    for task in TASKS:
        t0 = time.time()
        if scope != "stream":
            W = jnp.zeros((H, H), jnp.float32)
        W, hit, tot = run(W, data[task], E)
        hit, tot = np.asarray(hit), np.asarray(tot)
        acc = hit / np.maximum(tot, 1)
        print(
            f"{task} {mode} lr {lr} {scope}: positions {int(tot.sum())}  base",
            " ".join(f"{expected(acc[0, q]):.2f}" for q in range(4)),
            " | with W",
            " ".join(f"{expected(acc[1, q]):.2f} ({expected(acc[1, q]) - expected(acc[0, q]):+.3f})" for q in range(4)),
            f"[{time.time() - t0:.0f}s]",
            flush=True,
        )
