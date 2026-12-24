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
"""A test-time-trained memory for the DFly drafter (goal item 1, as the user defined it on 2026-12-23):
each request carries a small state (HEADS x D x D) that the verified tokens update after every step,
and every draft slot reads it before the LM head; a learned initial state per task (the plugin),
picked by routing the request's first-step states, gives later requests a warm start.

  read:   y' = y + V^T [g_h W_h q_h]_h + O [W_h q_h]_h,   q = norm_h(P rms(y))
  write:  W_h <- a_h W_h + b_h sum_j (v_j - W_h k_j) k_j^T over the slots the step revealed,
          k = norm_h(P rms(y_j)), v = V^T-side: V rms(lm_head row of target token j)
  (queries and keys share P, so a read is a similarity search from the start; a value read back
  through V^T points at its token's LM head row, so the gains g alone already raise its logit)
y is the drafter's corrected state (the retrained correction, frozen). Trained offline on the dumped
requests, unrolled step by step: Q, K, V, O (O starts at 0, so the module starts as the drafter),
the gates a, b and the per-task initial states. The drafter, embedding and LM head stay frozen.

Usage (one chip): train_ttt.py [--epochs 1] [--steps 128] [--save corr/ttt.npz] [--final]
Validation: TD7/TD7b training-set requests with crc32(id) % 10 == 0; --final also scores TD7's
held-out segment once. Prints accepted drafts a step (teacher-forced chain) by step index within the
request, per task: base, the memory from zero, and the memory from the routed task state.
"""

import argparse
import os
import sys
import time
import zlib

import jax
import jax.numpy as jnp
import numpy as np
import optax

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import train_corr as tc  # noqa: E402

K, H, HEADS, D = 7, 3072, 8, 64
RUNS = [os.path.join(HERE, "runs", r) for r in ("TD7", "TD7b")]
BUCKETS = ((1, 1), (2, 4), (5, 16), (17, 64), (65, 512))


def load():
    """Per request: run index, rows in order, segment, task; and the per-run arrays."""
    data, reqs = [], []
    for ri, run in enumerate(RUNS):
        r_, a_, _, _ = tc.parse(run, K)
        z = np.load(os.path.join(run, f"labels_k{K}.npz"), allow_pickle=True)
        hid = np.fromfile(os.path.join(run, "dump.bin"), dtype=np.int16).reshape(len(r_), K, H)
        data.append((a_, hid, z["prev"], z["lab"], z["task"]))
        for name, lo, hi, _, _ in tc.segments(run):
            by = {}
            for i in range(lo, hi):
                if not r_[i].startswith("__"):
                    by.setdefault(r_[i], []).append(i)
            for req, rows in by.items():
                rows = np.array(rows)
                a = a_[rows]
                if np.any(np.diff(a) <= 0) or (z["lab"][rows[0]] < 0).all():
                    continue
                seg = name if name == "holdout" else (
                    "val" if zlib.crc32(req.encode()) % 10 == 0 else "train")
                reqs.append((ri, rows, seg, z["task"][rows[0]]))
    return data, reqs


def batch(data, items, S):
    """[B, S, ...] arrays for the first S steps of each request."""
    B = len(items)
    x = np.zeros((B, S, K, H), np.int16)
    pv = np.zeros((B, S, K), np.int32)
    lb = np.full((B, S, K), -1, np.int32)
    rev = np.zeros((B, S), np.int32)
    for b, (ri, rows, _, _) in enumerate(items):
        a_, hid, prev, lab, _ = data[ri]
        rows = rows[:S]
        n = len(rows)
        x[b, :n] = hid[rows]
        pv[b, :n] = np.maximum(prev[rows], 0)
        lb[b, :n] = lab[rows]
        a = a_[rows]
        rev[b, : n - 1] = np.minimum(np.diff(a), K)
    return x, pv, lb, rev


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--steps", type=int, default=128, help="steps per request in training")
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--save")
    ap.add_argument("--load")
    ap.add_argument("--final", action="store_true")
    ap.add_argument("--eval-reqs", type=int, default=600)
    args = ap.parse_args()
    t0 = time.time()
    data, reqs = load()
    tasks = sorted({t for _, _, s, t in reqs if s != "holdout"})
    tid = {t: i for i, t in enumerate(tasks)}
    sets = {s: [r for r in reqs if r[2] == s] for s in ("train", "val", "holdout")}
    print({s: len(v) for s, v in sets.items()}, tasks, f"{time.time() - t0:.0f}s", flush=True)

    dev = jax.devices()[0]
    E = jax.device_put(tc.tensor("model.embed_tokens.weight"), dev)
    LM = jax.device_put(tc.tensor("lm_head.weight"), dev)
    z = np.load(os.path.join(HERE, "corr/k7b_base_lr15.npz"))
    corr = {k: jnp.asarray(z[k]) for k in z.files}
    init = jax.nn.initializers.normal(1.0 / np.sqrt(H))
    keys = jax.random.split(jax.random.PRNGKey(0), 4)
    theta = {
        "k": init(keys[1], (H, HEADS * D)), "v": init(keys[2], (H, HEADS * D)),
        "g": jnp.zeros((HEADS,)), "o": jnp.zeros((HEADS * D, H)),
        "a": jnp.full((HEADS,), 4.0), "b": jnp.full((HEADS,), 0.0),
        "w0": jnp.zeros((len(tasks), HEADS, D, D)),
    }
    if args.load:
        zz = np.load(args.load)
        theta = {k: jnp.asarray(zz[k]) for k in zz.files}

    def heads(x):
        x = x.reshape(*x.shape[:-1], HEADS, D)
        return x / (jnp.linalg.norm(x, axis=-1, keepdims=True) + 1e-6)

    def forward(th, x16, pv, lb, rev, w0):
        """[B, S, K, H] states after the memory read, with the memory written step by step."""
        B, S = pv.shape[:2]
        h = jax.lax.bitcast_convert_type(x16, jnp.bfloat16).reshape(-1, H)
        y = tc.correct(corr, h, E[pv.reshape(-1)], None)
        yn = tc.rms(y, jnp.ones((H,), jnp.bfloat16)).astype(jnp.float32)
        k = heads(yn @ th["k"]).reshape(B, S, K, HEADS, D)
        q = k
        en = tc.rms(LM[jnp.maximum(lb, 0).reshape(-1)], jnp.ones((H,), jnp.bfloat16))
        v = (en.astype(jnp.float32) @ th["v"]).reshape(B, S, K, HEADS, D)
        m = ((jnp.arange(K)[None, None] < rev[..., None]) & (lb >= 0)).astype(jnp.float32)
        a = jax.nn.sigmoid(th["a"])[None, :, None, None]
        b = jax.nn.sigmoid(th["b"])[None, :, None, None]

        def step(W, inp):
            qs, ks, vs, ms = inp
            read = jnp.einsum("bhij,bkhj->bkhi", W, qs)
            err = (vs - jnp.einsum("bhij,bkhj->bkhi", W, ks)) * ms[..., None, None]
            W = a * W + b * jnp.einsum("bkhi,bkhj->bhij", err, ks)
            return W, read

        sw = lambda t: jnp.swapaxes(t, 0, 1)
        _, read = jax.lax.scan(step, w0, (sw(q), sw(k), sw(v), sw(m)))
        read = sw(read)
        o = (read * th["g"][:, None]).reshape(B, S, K, HEADS * D) @ th["v"].T
        o = o + read.reshape(B, S, K, HEADS * D) @ th["o"]
        return y.reshape(B, S, K, H) + o, y.reshape(B, S, K, H)

    def loss_fn(th, x16, pv, lb, rev, task):
        out, _ = forward(th, x16, pv, lb, rev, th["w0"][task])
        logits = jnp.einsum("bskh,vh->bskv", out.astype(jnp.bfloat16), LM,
                            preferred_element_type=jnp.float32)
        ce = jax.nn.logsumexp(logits, -1) - jnp.take_along_axis(
            logits, jnp.maximum(lb, 0)[..., None], -1)[..., 0]
        known = (lb >= 0).astype(jnp.float32)
        return (ce * known).sum() / known.sum()

    @jax.jit
    def predict(th, x16, pv, lb, rev, w0):
        out, y = forward(th, x16, pv, lb, rev, w0)
        top = lambda t: jnp.argmax(jnp.einsum("bskh,vh->bskv", t.astype(jnp.bfloat16), LM,
                                              preferred_element_type=jnp.float32), -1)
        return top(out), top(y)

    # Routing: each task's mean first-step state over training requests (rms-normed).
    @jax.jit
    def first_state(x16, pv):
        h = jax.lax.bitcast_convert_type(x16, jnp.bfloat16).reshape(-1, H)
        y = tc.correct(corr, h, E[pv.reshape(-1)], None)
        return tc.rms(y, jnp.ones((H,), jnp.bfloat16)).astype(jnp.float32).reshape(-1, K, H).mean(1)

    def firsts(items):
        out = []
        for s in range(0, len(items), 64):
            x, pv, _, _ = batch(data, items[s:s + 64], 1)
            out.append(np.asarray(first_state(x[:, 0], pv[:, 0])))
        f = np.concatenate(out)
        return f / np.linalg.norm(f, axis=1, keepdims=True)

    def centroids():
        sample = [r for r in sets["train"]][::4]
        f = firsts(sample)
        c = np.stack([f[[i for i, r in enumerate(sample) if r[3] == t]].mean(0) for t in tasks])
        return c / np.linalg.norm(c, axis=1, keepdims=True)

    def evaluate(th, items, tag, cent):
        """Accepted drafts by step bucket and task: base / memory from 0 / routed plugin."""
        S = 512
        route = np.argmax(firsts(items) @ cent.T, 1)
        res = {}
        for s in range(0, len(items), 2):
            chunk = items[s:s + 2]
            x, pv, lb, rev = batch(data, chunk, S)
            n_steps = [min(len(r[1]), S) for r in chunk]
            pad = 2 - len(chunk)
            if pad:
                x, pv, lb, rev = (np.concatenate([t, t[:1]]) for t in (x, pv, lb, rev))
            zero = jnp.zeros((2, HEADS, D, D))
            routed = th["w0"][jnp.asarray(np.pad(route[s:s + 2], (0, pad), mode="edge"))]
            mem0, base = predict(th, x, pv, lb, rev, zero)
            memr, _ = predict(th, x, pv, lb, rev, routed)
            for b, r in enumerate(chunk):
                n = n_steps[b]
                y = lb[b, :n]
                full = (y >= 0).all(1)
                st = np.arange(1, n + 1)[full]
                for name, p in (("base", base), ("memory", mem0), ("memory+plugin", memr)):
                    right = (np.asarray(p[b, :n]) == y)[full]
                    for bi, (lo, hi) in enumerate(BUCKETS):
                        sel = (st >= lo) & (st <= hi)
                        if sel.any():
                            res.setdefault((name, r[3], bi), []).append(right[sel])
        print(f"{tag}: accepted drafts a step by step index (" + ", ".join(
            f"{lo}-{hi}" for lo, hi in BUCKETS) + ")", flush=True)
        for t in sorted({key[1] for key in res}):
            for name in ("base", "memory", "memory+plugin"):
                cells = []
                for bi in range(len(BUCKETS)):
                    rr = res.get((name, t, bi))
                    cells.append("-" if not rr else
                                 f"{np.cumprod(np.concatenate(rr), 1).sum(1).mean():.2f}")
                last = res.get((name, t, len(BUCKETS) - 1)) or res.get((name, t, len(BUCKETS) - 2))
                cum = " ".join(f"{v:.2f}" for v in np.cumprod(np.concatenate(last), 1).mean(0)) \
                    if last else ""
                print(f"  {t:7s} {name:14s} " + " | ".join(cells) + f"   late cum: {cum}",
                      flush=True)

    cent = centroids()
    rng = np.random.default_rng(0)
    val_items = [sets["val"][i] for i in sorted(rng.choice(
        len(sets["val"]), min(args.eval_reqs, len(sets["val"])), replace=False))]
    if args.epochs > 0:
        per_epoch = len(sets["train"]) // args.batch
        steps = int(per_epoch * args.epochs)
        sched = optax.warmup_cosine_decay_schedule(0.0, args.lr, min(100, steps // 10), steps)
        opt = optax.chain(optax.clip_by_global_norm(1.0), optax.adam(sched))
        state = opt.init(theta)

        @jax.jit
        def train_step(th, st, x16, pv, lb, rev, task):
            loss, g = jax.value_and_grad(loss_fn)(th, x16, pv, lb, rev, task)
            upd, st = opt.update(g, st, th)
            return optax.apply_updates(th, upd), st, loss

        t1 = time.time()
        for s in range(steps):
            if s % per_epoch == 0:
                order = rng.permutation(len(sets["train"]))
            items = [sets["train"][i] for i in
                     order[(s % per_epoch) * args.batch:(s % per_epoch + 1) * args.batch]]
            x, pv, lb, rev = batch(data, items, args.steps)
            task = jnp.asarray([tid[r[3]] for r in items])
            theta, state, loss = train_step(theta, state, x, pv, lb, rev, task)
            if s % 100 == 0 or s == steps - 1:
                print(f"step {s}/{steps} loss {float(loss):.4f} g "
                      f"{np.round(np.asarray(theta['g']), 2).tolist()} gates a "
                      f"{np.round(np.asarray(jax.nn.sigmoid(theta['a'])), 3).tolist()} b "
                      f"{np.round(np.asarray(jax.nn.sigmoid(theta['b'])), 3).tolist()} "
                      f"{time.time() - t1:.0f}s", flush=True)
        if args.save:
            np.savez(args.save, **{k: np.asarray(v) for k, v in theta.items()})
    ce_fn = jax.jit(loss_fn)
    no_mem = dict(theta, g=jnp.zeros_like(theta["g"]), o=jnp.zeros_like(theta["o"]))
    ces = np.zeros(2)
    for s in range(0, min(len(val_items), 400), args.batch):
        items = val_items[s:s + args.batch]
        if len(items) < args.batch:
            break
        x, pv, lb, rev = batch(data, items, args.steps)
        task = jnp.asarray([tid[r[3]] for r in items])
        ces += [float(ce_fn(no_mem, x, pv, lb, rev, task)), float(ce_fn(theta, x, pv, lb, rev, task))]
    print(f"val cross-entropy: base {ces[0] / (s // args.batch):.4f} memory {ces[1] / (s // args.batch):.4f}",
          flush=True)
    evaluate(theta, val_items, "val", cent)
    if args.final:
        evaluate(theta, sets["holdout"], "holdout", cent)


if __name__ == "__main__":
    main()
