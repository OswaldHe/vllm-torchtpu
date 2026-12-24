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
"""Offline: a test-time-trained correction of the DFly drafter's final hidden
state, learned online with the delta rule from verified tokens.

Usage: sim_ttt.py DUMP TAG [HEAD.pt]
  DUMP.idx / DUMP.bin: a c1 run's per-step drafter states (row 0): "step anchor
  slot bonus routed..." and 7 x 3072 bf16 hidden states (`corrected`) per line.
  TAG: the run's client tag (out/TAGc1_{code,json,write}.jsonl, in that order).

For each step's positions whose drafter prefix is right (the hidden state is
the true prefix's), the drafter's top-1 under the base head and under
h + W h, W updated after the step (its labels are the next step's truth):
    W <- W - lr * (E^T softmax(E (h + W h)) - e_y) h^T / |h|^2
Also a per-token logit bias b (b <- b - lr * (softmax - onehot)).
Reports accuracy given a right prefix, by request quarter, and the expected
accepted drafts of 7 (sum over k of the product of the first k accuracies).
"""

import json
import os
import sys
import time

import numpy as np
import torch

torch.set_num_threads(int(os.environ.get("SIM_THREADS", "64")))
DUMP, TAG = sys.argv[1], sys.argv[2]
HEAD = sys.argv[3] if len(sys.argv) > 3 else "lm_head.pt"
D, H = 7, 3072

E = torch.load(HEAD).float()  # [V, H]
lines = [l.split() for l in open(DUMP + ".idx")]
hid = np.fromfile(DUMP + ".bin", dtype=np.int16).reshape(len(lines), D, H)

import os

TASKS = tuple(os.environ.get("SIM_TASKS", "code,json,write").split(","))
records = []
for task in TASKS:
    for l in open(f"out/{TAG}c1_{task}.jsonl"):
        r = json.loads(l)
        out = [t for _, ids in r["chunks"] for t in ids]
        records.append((task, r["prompt_ids"] + out, len(r["prompt_ids"])))

# Requests: each run of one slot belongs to the next request (in order) whose
# tokens hold the run's bonus tokens at their anchors.
runs, prev, last = [], None, 0
for i, l in enumerate(lines):
    # A new slot, or an anchor going back: another request.
    if l[2] != prev or int(l[1]) < last:
        runs.append([])
        prev = l[2]
    last = int(l[1])
    runs[-1].append(i)


def fits(r, run):
    full = records[r][1]
    # A request's first step anchors at its first output token.
    if int(lines[run[0]][1]) != records[r][2]:
        return False
    inside = [i for i in run if int(lines[i][1]) < len(full)]
    good = sum(full[int(lines[i][1])] == int(lines[i][3]) for i in inside)
    return len(inside) > 0 and good >= 0.6 * len(run)


req, pointer, unplaced = [None] * len(lines), 0, 0
for run in runs:
    for r in range(pointer, min(pointer + 40, len(records))):
        if fits(r, run):
            pointer = r
            for i in run:
                req[i] = r
            break
    else:
        unplaced += len(run)
print(f"{len(lines)} steps, {len(runs)} slot runs, {len(set(x for x in req if x is not None))} "
      f"requests placed, {unplaced} steps unplaced", flush=True)


nxt = [None] * len(lines)
last_of = {}
for i in range(len(lines) - 1, -1, -1):
    r = req[i]
    if r is not None:
        nxt[i] = last_of.get(r)
        last_of[r] = int(lines[i][1])

SHARDS = 8


def to_f32(i):
    return torch.from_numpy(hid[i].astype(np.int16)).view(torch.bfloat16).float()


def run(task, mode, lr, scope):
    """Accuracy given a right prefix per position, per request quarter."""
    W = torch.zeros(H, H)
    b = torch.zeros(E.shape[0])
    rows = [i for i in range(len(lines)) if req[i] is not None and records[req[i]][0] == task]
    reqs = sorted({req[i] for i in rows})
    quarter = {r: min(3, 4 * k // len(reqs)) for k, r in enumerate(reqs)}
    hit = np.zeros((2, 4, D))
    tot = np.zeros((4, D))
    last = None
    for i in rows:
        r = req[i]
        if scope == "request" and r != last:
            W.zero_()
            b.zero_()
        last = r
        full, a = records[r][1], int(lines[i][1])
        n = min(D, len(full) - a - 1)
        if n <= 0:
            continue
        h = to_f32(i)[:n]
        y = torch.tensor(full[a + 1 : a + 1 + n])
        base = h @ E.T
        own = base.argmax(-1)
        # Positions whose drafter prefix is right.
        right = torch.cumprod(torch.cat([torch.ones(1), (own[:-1] == y[:-1]).float()]), 0) > 0
        if mode in ("W", "Wc"):
            hc = h + h @ W.T
            logits = hc @ E.T
        elif mode in ("b", "perc"):
            logits = base + b
        else:
            logits = base
        if mode == "cand":
            # What the chip can do: each vocabulary shard's best (the int8
            # head's per-rank top-1) and the 64 tokens the bias raises most.
            V = base.shape[1]
            shard = -(-V // SHARDS)
            per = torch.nn.functional.pad(base, (0, shard * SHARDS - V), value=-1e9)
            best = per.view(n, SHARDS, shard).argmax(-1) + torch.arange(SHARDS) * shard
            raised = torch.topk(b, 64).indices.expand(n, -1)
            cand = torch.cat([best, raised], 1)
            score = base.gather(1, cand) + b[cand]
            pred = cand.gather(1, score.argmax(1, keepdim=True))[:, 0]
        else:
            pred = logits.argmax(-1)
        q = quarter[r]
        for k in range(n):
            if right[k]:
                tot[q, k] += 1
                hit[0, q, k] += own[k] == y[k]
                hit[1, q, k] += pred[k] == y[k]
        # Learn only what the step's verify reveals: up to the next anchor.
        limit = nxt[i] if nxt[i] is not None else a + n
        revealed = torch.arange(n) + a + 1 <= limit
        m = (right & revealed).nonzero().flatten()
        if len(m) == 0 or mode == "none":
            continue
        if mode in ("perc", "cand"):
            wrong = m[pred[m] != y[m]]
            b.index_add_(0, y[wrong], torch.full((len(wrong),), lr))
            b.index_add_(0, pred[wrong], torch.full((len(wrong),), -lr))
            continue
        if mode == "Wc":
            # What the chip can afford: a softmax over each vocabulary shard's
            # best token (the int8 head's per-rank top-1) and the truth.
            V = logits.shape[1]
            shard = -(-V // SHARDS)
            per = torch.nn.functional.pad(logits[m], (0, shard * SHARDS - V), value=-1e9)
            best = per.view(len(m), SHARDS, shard).argmax(-1) + torch.arange(SHARDS) * shard
            cand = torch.cat([best, y[m].unsqueeze(1)], 1)  # [m, 9]
            lc = logits[m].gather(1, cand)
            lc[:, -1] = torch.where((best == y[m].unsqueeze(1)).any(1), -1e9, lc[:, -1])
            pc = torch.softmax(lc, -1)
            g = (pc.unsqueeze(-1) * E[cand]).sum(1) - E[y[m]]
            hm = h[m]
            W -= lr * (g.T @ (hm / (hm * hm).sum(-1, keepdim=True)))
            continue
        p = torch.softmax(logits[m], -1)
        if mode == "W":
            g = p @ E - E[y[m]]  # [m, H]
            hm = h[m]
            W -= lr * (g.T @ (hm / (hm * hm).sum(-1, keepdim=True)))
        else:
            p[torch.arange(len(m)), y[m]] -= 1
            b -= lr * p.sum(0)
    acc = hit / np.maximum(tot, 1)
    run.last_bias = b
    return acc, tot


def expected(acc):
    return float(np.cumprod(acc).sum())


for task in TASKS:
    t0 = time.time()
    base, tot = run(task, "none", 0, "global")
    print(f"{task}: positions {int(tot.sum())}, base acc by quarter (exp. accepted of 7):",
          " ".join(f"{expected(base[0, q]):.2f}" for q in range(4)), flush=True)
    modes = (("b", 0.3, "global"), ("b", 0.3, "request"), ("perc", 1.0, "global"),
             ("cand", 1.0, "global"), ("cand", 3.0, "global"))
    if len(sys.argv) > 4:  # e.g. W:0.1:request,W:0.1:global
        modes = tuple((m, float(lr), sc) for m, lr, sc in (x.split(":") for x in sys.argv[4].split(",")))
    for mode, lr, scope in modes:
        acc, _ = run(task, mode, lr, scope)
        print(f"  {mode} lr {lr} {scope}:",
              " ".join(f"{expected(acc[1, q]):.2f} ({expected(acc[1, q]) - expected(acc[0, q]):+.3f})" for q in range(4)),
              f"[{time.time() - t0:.0f}s]", flush=True)
