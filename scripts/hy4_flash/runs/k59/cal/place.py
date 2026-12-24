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
"""Static expert placement for Hy4-Flash (TPU_EXPERT_PLACEMENT) from route counts.

Inputs: npz files saved by the calibration patch, one [8, E] array per MoE layer:
  rows 0/1 routes in decode (<= 64 tokens) / prefill steps, rows 2/3 steps the expert was
  routed to, rows 4/5 its 128-row tiles, rows 6/7 [tokens, steps].
Cost per rank, after the FP8 MoE kernel (kernels/moe_dense_expert_w8.py):
  c1 decode   routes (one token's 16 experts, each a weight DMA)
  c64 decode  steps routed to (every routed expert costs one weight DMA)
  prefill     4.4 us per routed expert (its DMA hides the first tile) + 3.8 us per further tile
Each load is normalized to a mean of 1 per rank; a layer's placement minimizes the sum of the
three loads' maxima over ranks (greedy, then pairwise swaps).

Usage: place.py OUT.json FIT.npz[,FIT2.npz] [EVAL.npz ...]
"""

import json
import re
import sys

import numpy as np

SHARDS = 8


def loads(path):
    data = np.load(path)
    out = {}
    for name in data.files:
        m = re.search(r"layers\.(\d+)\.", name)
        a = data[name].astype(np.float64)
        c1 = a[0]
        c64 = a[2]
        pf = 4.4 * a[3] + 3.8 * (a[5] - a[3])
        out[int(m.group(1))] = np.stack([c1, c64, pf])
    return out


def normalize(v):
    # Mean per rank of 1: the sum over experts is SHARDS.
    s = v.sum(axis=1, keepdims=True)
    return np.where(s > 0, v * SHARDS / np.maximum(s, 1e-30), 0.0)


def maxima(v, ranks):
    per = np.stack([v[:, r].sum(axis=1) for r in ranks], axis=1)  # [3, SHARDS]
    return per.max(axis=1)


def solve(v):
    experts = v.shape[1]
    per = experts // SHARDS
    score = v.sum(axis=0)
    ranks = [[] for _ in range(SHARDS)]
    tot = np.zeros((3, SHARDS))
    for e in np.argsort(-score):
        open_ = [r for r in range(SHARDS) if len(ranks[r]) < per]
        best = min(open_, key=lambda r: (np.max(tot + v[:, [e]] * (np.arange(SHARDS) == r), axis=1).sum(), r))
        ranks[best].append(int(e))
        tot[:, best] += v[:, e]
    # Pairwise swaps from the ranks holding a maximum.
    for _ in range(4000):
        obj = tot.max(axis=1).sum()
        hot = set(int(x) for x in tot.argmax(axis=1))
        improved = False
        for r in hot:
            for i, a in enumerate(ranks[r]):
                for q in range(SHARDS):
                    if q == r:
                        continue
                    b_list = np.array(ranks[q])
                    delta = v[:, b_list] - v[:, [a]]  # [3, per]: moving a -> q, b -> r
                    new_r = tot[:, [r]] + delta
                    new_q = tot[:, [q]] - delta
                    others = np.delete(tot, [r, q], axis=1).max(axis=1, keepdims=True)
                    objs = np.maximum(np.maximum(new_r, new_q), others).sum(axis=0)
                    j = int(np.argmin(objs))
                    if objs[j] < obj - 1e-9:
                        b = ranks[q][j]
                        ranks[r][i], ranks[q][j] = b, a
                        tot[:, r] += v[:, b] - v[:, a]
                        tot[:, q] += v[:, a] - v[:, b]
                        improved = True
                        break
                if improved:
                    break
            if improved:
                break
        if not improved:
            break
    return [sorted(x) for x in ranks]


def report(label, fit_layers, eval_sets, table):
    for name, ev in eval_sets:
        ident, placed = np.zeros(3), np.zeros(3)
        for layer, v in ev.items():
            v = normalize(v)
            experts = v.shape[1]
            linear = [list(range(r * experts // SHARDS, (r + 1) * experts // SHARDS)) for r in range(SHARDS)]
            ident += maxima(v, linear)
            placed += maxima(v, table[layer])
        n = len(ev)
        print(f"{label} on {name}: max rank load / mean (c1, c64, prefill) "
              f"linear {np.round(ident / n, 3)} -> placed {np.round(placed / n, 3)}")


def main():
    out, fit, evals = sys.argv[1], sys.argv[2].split(","), sys.argv[3:]
    fit_sets = [loads(p) for p in fit]
    layers = sorted(fit_sets[0])
    table = {}
    for layer in layers:
        v = sum(normalize(s[layer]) for s in fit_sets)
        table[layer] = solve(normalize(v))
    experts = fit_sets[0][layers[0]].shape[1]
    json.dump({"experts": experts, "shards": SHARDS,
               "layers": {str(k): v for k, v in table.items()}}, open(out, "w"))
    report("fit " + "+".join(fit), layers, [(p, loads(p)) for p in fit + evals], table)


main()
