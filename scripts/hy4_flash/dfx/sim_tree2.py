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
"""Sizes tree verification for the DFly drafter with the retrained correction
(goal item 3), teacher-forced on dumped slot states (src_tdump runs).

For each validation row (training prompts, crc32(req) % 10 == 0, every label
known) it computes the corrected chain's top-2 tokens and probabilities per
slot, then the accepted drafts of a step under:
  chain       the served linear chain (7 drafts);
  b@j L       one branch at depth j: the rank-2 token there, then the chain's
              continuation, L nodes in all (verified in the same pass);
  b@best L    the branch at the depth that maximizes the drafter's own
              probability that it takes over: prod_{i<j} p1_i * p2_j;
  grp         the branch's nodes end at the IndexPool group end (positions
              4g + 3) at or after the divergence, so no 4-token group mixes
              branch and chain tokens;
  oracle      every rank-2 branch (one per depth, full length).
A branch node is right when it is the target's token, so its slots after the
rank-2 token read the true previous token: the teacher-forced slots are the
branch's own.

Usage (from the kit directory, nothing else on chip N):
  TPU_VISIBLE_CHIPS=N TPU_PROCESS_BOUNDS=1,1,1 TPU_CHIPS_PER_PROCESS_BOUNDS=1,1,1 \
  python -I dfx/sim_tree2.py dfx/corr/k7b_base_lr15.npz RUN [RUN...] [--rows N]
"""

import argparse
import os
import sys
import time
import zlib

import jax
import jax.numpy as jnp
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train_corr import H, correct, segments, tensor  # noqa: E402

K = 7


def light_parse(run):
    """req ids and anchors of dump.idx."""
    reqs, anchors = [], []
    with open(os.path.join(run, "dump.idx")) as f:
        for line in f:
            r, a, _ = line.split(" ", 2)
            reqs.append(r)
            anchors.append(int(a))
    return reqs, np.array(anchors, np.int64)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("params")
    ap.add_argument("run", nargs="+")
    ap.add_argument("--rows", type=int, default=60000, help="validation rows per run")
    args = ap.parse_args()
    t0 = time.time()
    hid, lab, prev, task, anch = [], [], [], [], []
    for run in args.run:
        reqs, anchors = light_parse(run)
        z = np.load(os.path.join(run, f"labels_k{K}.npz"), allow_pickle=True)
        pv, lb, tk = z["prev"], z["lab"], z["task"]
        train = np.zeros(len(reqs), bool)
        for name, lo, hi, _, _ in segments(run):
            if name == "train":
                train[lo:hi] = True
        val = np.array([zlib.crc32(r.encode()) % 10 == 0 for r in reqs]) & train
        idx = np.nonzero(val & (lb >= 0).all(1))[0]
        idx = idx[np.linspace(0, len(idx) - 1, min(args.rows, len(idx))).astype(np.int64)]
        mm = np.memmap(os.path.join(run, "dump.bin"), dtype=np.int16, mode="r",
                       shape=(len(reqs), K, H))
        hid.append(np.asarray(mm[idx]))
        lab.append(lb[idx]), prev.append(pv[idx]), task.append(tk[idx]), anch.append(anchors[idx])
        print(run, "rows", len(idx), f"{time.time() - t0:.0f}s", flush=True)
    hid, lab, prev = np.concatenate(hid), np.concatenate(lab), np.concatenate(prev)
    task, anch = np.concatenate(task), np.concatenate(anch)

    z = np.load(args.params)
    p = {k: jnp.asarray(z[k]) for k in z.files}
    E = jnp.asarray(tensor("model.embed_tokens.weight"))
    LM = jnp.asarray(tensor("lm_head.weight"))

    @jax.jit
    def top2(x16, pv):
        h = jax.lax.bitcast_convert_type(x16, jnp.bfloat16)
        ys = [correct(p, h[:, k], E[pv[:, k]], None).astype(jnp.bfloat16) for k in range(K)]
        y = jnp.stack(ys, 1)
        logits = jnp.einsum("bkh,vh->bkv", y, LM, preferred_element_type=jnp.float32)
        val, ix = jax.lax.top_k(logits, 2)
        lse = jax.nn.logsumexp(logits, -1)
        return ix.astype(jnp.int32), jnp.exp(val - lse[..., None])

    @jax.jit
    def served(x16, bonus):
        """The free-running chain's top-1 probabilities and rank-2 probability
        (previous token = the chain's own draft), as the server sees them."""
        h = jax.lax.bitcast_convert_type(x16, jnp.bfloat16)
        pv, p1s, p2s = bonus, [], []
        for k in range(K):
            y = correct(p, h[:, k], E[pv], None).astype(jnp.bfloat16)
            logits = jnp.einsum("bh,vh->bv", y, LM, preferred_element_type=jnp.float32)
            val, ix = jax.lax.top_k(logits, 2)
            pr = jnp.exp(val - jax.nn.logsumexp(logits, -1)[:, None])
            p1s.append(pr[:, 0]), p2s.append(pr[:, 1])
            pv = ix[:, 0]
        return jnp.stack(p1s, 1), jnp.stack(p2s, 1)

    B = 512
    n = len(lab)
    t12 = np.zeros((n, K, 2), np.int32)
    p12 = np.zeros((n, K, 2), np.float32)
    ps12 = np.zeros((n, K, 2), np.float32)
    for s in range(0, n, B):
        jj = np.arange(s, min(s + B, n))
        pad = np.pad(jj, (0, B - len(jj)), mode="edge")
        ix, pr = top2(hid[pad], np.maximum(prev[pad], 0))
        t12[jj], p12[jj] = np.asarray(ix)[: len(jj)], np.asarray(pr)[: len(jj)]
        # The bonus is the token before slot 1: the teacher-forced prev[:, 0].
        q1, q2 = served(hid[pad], np.maximum(prev[pad, 0], 0))
        ps12[jj, :, 0], ps12[jj, :, 1] = np.asarray(q1)[: len(jj)], np.asarray(q2)[: len(jj)]
    print(f"top-2 done {time.time() - t0:.0f}s", flush=True)

    r1 = t12[..., 0] == lab
    r2 = t12[..., 1] == lab
    run1 = np.cumprod(r1, 1)
    chain = run1.sum(1)

    ar = np.arange(n)

    def branch(j, L):
        """Accepted drafts with one branch at depth j (1-based, per row array
        or int) of L nodes (per row array or int): the rank-2 token at slot
        j, then up to L - 1 chain slots after it."""
        j = np.broadcast_to(np.asarray(j), (n,)).astype(np.int64)
        L = np.broadcast_to(np.asarray(L), (n,)).astype(np.int64)
        takes = (chain == j - 1) & (L > 0) & r2[ar, np.clip(j - 1, 0, K - 1)]
        cont = np.zeros(n, np.int64)
        alive = np.ones(n, bool)
        for k in range(1, K):
            col = j - 1 + k  # 0-based chain slot of the branch's node k + 1
            ok = alive & (col < K) & (k < L) & r1[ar, np.clip(col, 0, K - 1)]
            cont += ok
            alive = ok
        return np.where(takes, j + cont, chain), np.maximum(L, 0)

    def group_len(j, repool):
        """Nodes from depth j to the IndexPool group end after the divergence
        position (inclusive with `repool`, else before it)."""
        pos = anch + j
        end = pos + (3 - pos % 4)
        return np.minimum(end - pos + (1 if repool else 0), K - j + 1)

    # Depth with the highest drafter probability of taking over.
    reach = np.cumprod(np.concatenate([np.ones((n, 1)), p12[:, :-1, 0]], 1), 1)
    best = np.argmax(reach * p12[..., 1], 1) + 1

    rows = [("chain", chain, np.zeros(n))]
    for j in (1, 2, 3):
        for L in (1, 2, 4, K - j + 1):
            acc, nodes = branch(j, L)
            rows.append((f"b@{j} L{L}", acc, nodes))
    for L in (2, 4, 7):
        acc, nodes = branch(best, np.minimum(L, K - best + 1))
        rows.append((f"b@best L{L}", acc, nodes))
    # The same choice from the served chain's probabilities, and the branch
    # cut where its own survival (drafter probabilities) falls below tau.
    reach_s = np.cumprod(np.concatenate([np.ones((n, 1)), ps12[:, :-1, 0]], 1), 1)
    take_s = reach_s * ps12[..., 1]
    best_s = np.argmax(take_s, 1) + 1
    for L in (2, 4, 7):
        acc, nodes = branch(best_s, np.minimum(L, K - best_s + 1))
        rows.append((f"b@served L{L}", acc, nodes))
    for tau in (0.02, 0.05, 0.1, 0.2):
        # Node k of the branch (k = 0 the rank-2 token) survives with
        # take * prod of the chain's teacher-forced top-1 probabilities after
        # it (the branch reads the true previous token while it is right).
        surv = take_s[ar, best_s - 1]
        L = np.zeros(n, np.int64)
        alive = surv >= tau
        for k in range(K):
            L += alive
            col = best_s + k  # 0-based slot of the branch's node k + 2
            nxt = np.where(col < K, p12[ar, np.clip(col, 0, K - 1), 0], 0.0)
            surv = surv * nxt
            alive = alive & (surv >= tau) & (col < K)
        acc, nodes = branch(best_s, L)
        rows.append((f"b@served tau{tau}", acc, nodes))
    for repool in (False, True):
        acc, nodes = branch(1, group_len(1, repool))
        rows.append((f"b@1 grp{'+re' if repool else ''}", acc, nodes))
        acc, nodes = branch(best, group_len(best, repool))
        rows.append((f"b@best grp{'+re' if repool else ''}", acc, nodes))
    orc = chain.copy()
    for j in range(1, K + 1):
        acc, _ = branch(j, K - j + 1)
        orc = np.maximum(orc, acc)
    rows.append(("oracle all rank-2", orc, np.full(n, K * (K + 1) // 2)))

    names = sorted(set(task))
    print("tokens a step (accepted drafts + 1); gain vs chain; branch nodes a step")
    print("| policy | " + " | ".join(names) + " | all |")
    print("| --- |" + " --- |" * (len(names) + 1))
    for name, acc, nodes in rows:
        cells = []
        for t in names + ["all"]:
            m = task == t if t != "all" else np.ones(n, bool)
            base = chain[m].mean() + 1
            tok = acc[m].mean() + 1
            cells.append(f"{tok:.3f} ({tok / base - 1:+.1%}, {nodes[m].mean():.1f})")
        print(f"| {name} | " + " | ".join(cells) + " |", flush=True)
    for t in names:
        m = task == t
        print(t, "rows", int(m.sum()), "p(rank2 right | rank1 wrong) by depth:",
              " ".join(f"{(r2[m][:, k] & ~r1[m][:, k]).sum() / max((~r1[m][:, k]).sum(), 1):.2f}"
                       for k in range(K)))


if __name__ == "__main__":
    main()
