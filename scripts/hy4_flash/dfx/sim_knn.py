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
"""Offline replay of a test-time associative memory for the DFly drafter (goal item 1 as the user
defined it on 2026-12-23: acceptance at later positions rises along a request as the drafter adapts
to it, and memories of earlier requests, routed by task, make it high from the first steps).

Memory entries are (key = the drafter's corrected state at a slot, projected to P dims and
normalized; value = the token the target produced there). A request's own entries become usable
once its verification revealed them (anchor + slot <= the current anchor). At each draft slot the
nearest entry (cosine) replaces the drafter's top-1 when its similarity is at least tau (own memory)
or tau_b (bank). The bank holds the entries of the training requests, split by task; a request routes
to the task whose mean first-step key is nearest to its own.

Usage (one chip): sim_knn.py EVAL [--tau 0.9,...] [--tau-b 0.95,...] [--reqs N]
  EVAL = val (training-set validation requests of TD7; bank without them) or holdout (TD7's held-out
  segment; bank = all TD7 training requests). Correction: corr/k7b_base_lr15.npz.
Prints accepted drafts a step (teacher-forced chain) by step index within the request, per task,
and the cumulative acceptance by position for the first and the last steps.
"""

import argparse
import os
import sys
import time
import zlib

import jax
import jax.numpy as jnp
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import train_corr as tc  # noqa: E402

K, H, P = 7, 3072, 512
RUN = os.path.join(HERE, "runs/TD7")
BUCKETS = ((1, 1), (2, 4), (5, 16), (17, 64), (65, 10**9))


def load():
    reqs, anchors, bonus, drafts = tc.parse(RUN, K)
    z = np.load(os.path.join(RUN, f"labels_k{K}.npz"), allow_pickle=True)
    hid = np.fromfile(os.path.join(RUN, "dump.bin"), dtype=np.int16).reshape(len(reqs), K, H)
    segs = {name: (lo, hi) for name, lo, hi, _, _ in tc.segments(RUN)}
    return reqs, anchors, hid, z["prev"], z["lab"], z["task"], segs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("eval", choices=("val", "holdout"))
    ap.add_argument("--tau", default="0.85,0.9,0.95")
    ap.add_argument("--tau-b", default="0.9,0.95,0.98")
    ap.add_argument("--reqs", type=int, default=600)
    args = ap.parse_args()
    t0 = time.time()
    reqs, anchors, hid, prev, lab, task, segs = load()
    R = len(reqs)
    rows = np.arange(R)
    tr_lo, tr_hi = segs["train"]
    in_train = (rows >= tr_lo) & (rows < tr_hi)
    is_val = np.array([zlib.crc32(r.encode()) % 10 == 0 for r in reqs])
    if args.eval == "val":
        ev = in_train & is_val
        bank_rows = in_train & ~is_val
    else:
        ho_lo, ho_hi = segs["holdout"]
        ev = (rows >= ho_lo) & (rows < ho_hi)
        bank_rows = in_train
    # Requests to replay: in order of first appearance, at most --reqs, all of them complete.
    order = {}
    for i in np.nonzero(ev)[0]:
        order.setdefault(reqs[i], []).append(i)
    names = [r for r, rs in order.items() if (lab[rs[0]] >= 0).any()]
    rng = np.random.default_rng(0)
    if len(names) > args.reqs:
        names = [names[i] for i in sorted(rng.choice(len(names), args.reqs, replace=False))]
    ev_rows = np.concatenate([order[r] for r in names])
    # The bank: training rows, every slot with a known label (subsampled to 2M entries).
    b_idx = np.argwhere(bank_rows[:, None] & (lab >= 0))
    if len(b_idx) > 2_000_000:
        b_idx = b_idx[np.sort(rng.choice(len(b_idx), 2_000_000, replace=False))]
    print(f"eval {args.eval}: {len(names)} requests, {len(ev_rows)} rows; bank {len(b_idx)} "
          f"entries; {time.time() - t0:.0f}s", flush=True)

    dev = jax.devices()[0]
    E = jax.device_put(tc.tensor("model.embed_tokens.weight"), dev)
    LM = jax.device_put(tc.tensor("lm_head.weight"), dev)
    z = np.load(os.path.join(HERE, "corr/k7b_base_lr15.npz"))
    params = {k: jnp.asarray(z[k]) for k in z.files}
    proj = jax.device_put(jax.random.normal(jax.random.PRNGKey(0), (H, P), jnp.float32)
                          / np.sqrt(P), dev)

    @jax.jit
    def states(x16, pv):
        """Top-1 drafts and projected, normalized keys of [B, K] slots."""
        h = jax.lax.bitcast_convert_type(x16, jnp.bfloat16)
        B = h.shape[0]
        y = tc.correct(params, h.reshape(B * K, H), E[pv.reshape(-1)], None).reshape(B, K, H)
        logits = jnp.einsum("bkh,vh->bkv", y.astype(jnp.bfloat16), LM,
                            preferred_element_type=jnp.float32)
        key = y @ proj
        key = key / jnp.linalg.norm(key, axis=-1, keepdims=True)
        return jnp.argmax(logits, -1).astype(jnp.int32), key.astype(jnp.float16)

    def run_states(idx):
        top, keys = [], []
        for s in range(0, len(idx), 256):
            ii = np.pad(idx[s:s + 256], (0, 256), mode="edge")[:256]
            t, k = states(hid[ii], np.maximum(prev[ii], 0))
            n = len(idx[s:s + 256])
            top.append(np.asarray(t)[:n])
            keys.append(np.asarray(k)[:n])
        return np.concatenate(top), np.concatenate(keys)

    ev_top, ev_key = run_states(ev_rows)
    print(f"eval states {time.time() - t0:.0f}s", flush=True)
    # Bank keys per row (all slots), then the entries.
    b_rows = np.unique(b_idx[:, 0])
    pos = np.searchsorted(b_rows, b_idx[:, 0])
    _, b_rowkey = run_states(b_rows)
    b_key = b_rowkey[pos, b_idx[:, 1]]
    b_tok = lab[b_idx[:, 0], b_idx[:, 1]]
    b_task = task[b_idx[:, 0]]
    tasks = sorted(set(b_task))
    print(f"bank states {time.time() - t0:.0f}s, tasks {tasks}", flush=True)

    # Per bank task: each eval slot's nearest entry (similarity, token), on the chip.
    q = jax.device_put(jnp.asarray(ev_key.reshape(-1, P)), dev)
    best_sim = np.zeros((len(tasks), q.shape[0]), np.float32)
    best_tok = np.zeros((len(tasks), q.shape[0]), np.int32)

    @jax.jit
    def nearest(qq, kk, tt):
        s = jnp.dot(qq, kk.T, preferred_element_type=jnp.float32)
        i = jnp.argmax(s, 1)
        return jnp.max(s, 1), tt[i]

    for c, name in enumerate(tasks):
        sel = b_task == name
        kk = jax.device_put(jnp.asarray(b_key[sel]), dev)
        tt = jax.device_put(jnp.asarray(b_tok[sel]), dev)
        sims, toks = [], []
        for s in range(0, q.shape[0], 1024):
            a, b = nearest(q[s:s + 1024], kk, tt)
            sims.append(np.asarray(a))
            toks.append(np.asarray(b))
        best_sim[c], best_tok[c] = np.concatenate(sims), np.concatenate(toks)
    best_sim = best_sim.reshape(len(tasks), len(ev_rows), K)
    best_tok = best_tok.reshape(len(tasks), len(ev_rows), K)
    # Routing: each task's mean first-step key (bank requests), against the request's own.
    first = {}
    for i in b_rows:
        first.setdefault(reqs[i], i)
    cent = []
    for name in tasks:
        f = [first[r] for r in first if task[first[r]] == name]
        cent.append(b_rowkey[np.searchsorted(b_rows, f)].astype(np.float32).mean((0, 1)))
    cent = np.stack(cent)
    cent /= np.linalg.norm(cent, axis=1, keepdims=True)
    print(f"bank search {time.time() - t0:.0f}s", flush=True)

    taus = [float(x) for x in args.tau.split(",")]
    taus_b = [float(x) for x in args.tau_b.split(",")]
    variants = [("base", None, None)] + [(f"own {t}", t, None) for t in taus] + [
        (f"own {t} + bank {tb}", t, tb) for t in taus for tb in taus_b] + [
        (f"bank {tb} only", None, tb) for tb in taus_b]
    # results[variant][task][bucket] -> list of per-step correct-slot rows
    res = {v[0]: {} for v in variants}
    offset = 0
    routed = {}
    for r in names:
        rs = np.array(order[r])
        n = len(rs)
        sl = slice(offset, offset + n)
        offset += n
        a = anchors[rs]
        y = lab[rs]
        full = (y >= 0).all(1)
        top = ev_top[sl]
        key = ev_key[sl].astype(np.float32).reshape(n * K, P)
        # Own memory: entry (s', j) is usable at step s once a[s'] + j + 1 <= a[s].
        sim = key @ key.T
        reveal = (a[:, None] + np.arange(1, K + 1)[None]).reshape(-1)
        usable = (reveal[None, :] <= np.repeat(a, K)[:, None]) & (y.reshape(-1) >= 0)[None, :]
        sim = np.where(usable, sim, -2.0)
        j = sim.argmax(1)
        own_sim = sim[np.arange(n * K), j].reshape(n, K)
        own_tok = y.reshape(-1)[j].reshape(n, K)
        c = int(np.argmax(cent @ key[:K].mean(0)))
        routed.setdefault(task[rs[0]], []).append(tasks[c])
        b_sim, b_tok_r = best_sim[c, sl], best_tok[c, sl]
        tname = task[rs[0]]
        step_no = np.arange(1, n + 1)
        for name, t, tb in variants:
            pred = top.copy()
            if tb is not None:
                pred = np.where(b_sim >= tb, b_tok_r, pred)
            if t is not None:
                use = own_sim >= t
                if tb is not None:
                    use &= own_sim >= np.where(b_sim >= tb, b_sim, -2)
                pred = np.where(use, own_tok, pred)
            right = (pred == y)[full]
            st = step_no[full]
            d = res[name].setdefault(tname, {})
            for bi, (lo, hi) in enumerate(BUCKETS):
                m = (st >= lo) & (st <= hi)
                if m.any():
                    d.setdefault(bi, []).append(right[m])
    print(f"replayed {time.time() - t0:.0f}s", flush=True)
    for tname, got in sorted(routed.items()):
        print(f"  {tname} routed to", {t: got.count(t) for t in sorted(set(got))})
    print()
    hdr = " | ".join(f"steps {lo}-{hi if hi < 10**9 else ''}" for lo, hi in BUCKETS)
    for name, _, _ in variants:
        print(f"{name}:")
        for tname in sorted(res[name]):
            cells = []
            for bi in range(len(BUCKETS)):
                rr = res[name][tname].get(bi)
                if not rr:
                    cells.append("-")
                    continue
                rr = np.concatenate(rr)
                cells.append(f"{np.cumprod(rr, 1).sum(1).mean():.2f} (n={len(rr)})")
            print(f"  {tname:7s} | " + " | ".join(cells))
    print("\nbuckets:", hdr)
    for name in ("base",) + tuple(v[0] for v in variants[1:] if v[0].startswith("own")):
        for tname in sorted(res[name]):
            parts = []
            for bi in (0, len(BUCKETS) - 2, len(BUCKETS) - 1):
                rr = res[name][tname].get(bi)
                if rr:
                    rr = np.concatenate(rr)
                    parts.append(f"steps {BUCKETS[bi][0]}+: " + " ".join(
                        f"{v:.2f}" for v in np.cumprod(rr, 1).mean(0)))
            print(f"{name:22s} {tname:7s} cum by position: " + " / ".join(parts))


if __name__ == "__main__":
    main()
