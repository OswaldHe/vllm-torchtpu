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
"""How the shared memory's candidates are chosen, on a run's c1 streams
(requests interleaved code, json, write; the last R requests' texts as rows).
At each step and cut (drafter prefix 0, 3, 5, 7, best cut taken as in
sim_corpus2.py), the candidates are the own text's continuation and each
row's. Policies:
  own-first: own if it matches, else the longest row match, newest on ties
             (what cc61e4d6 does);
  longest:   the longest match among own and rows (own on ties);
  vote:      among candidates whose match is within 1 of the longest, the
             continuation the most candidates share the first 2 tokens of;
  oracle:    the candidate with the most tokens right.
Prints tokens per step added over own-only, by task and quarter.
Usage: sim_search.py TAG R"""
import collections, json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from simlib import index_add, lookup, right, K
TAG, R = sys.argv[1], int(sys.argv[2])
CUTS = (0, 3, 5, 7)
POL = ("own-first", "anchor-only", "longest", "trie-2n", "oracle")
WEIGHT = {"trie-n": lambda n: n, "trie-2n": lambda n: 2.0 ** n, "trie-n2": lambda n: n * n}
tasks = ("code", "json", "write")
recs = {t: [json.loads(l) for l in open(f"out/{TAG}c1_{t}.jsonl")] for t in tasks}
order = [(t, i) for i in range(100) for t in tasks]
rows = []
stats = {t: [[0.0] * (len(POL) + 1) for _ in range(4)] for t in tasks}
STEPS = collections.Counter()

def pick(policy, own, cands, truth):
    """own: (n, cont) or (0, []); cands: [(n, cont)] newest first."""
    allc = ([own] if own[0] else []) + [c for c in cands if c[0]]
    if not allc:
        return []
    if policy == "own-first":
        if own[0]:
            return own[1]
        best = max(cands, key=lambda c: c[0])  # first max = newest
        return best[1]
    if policy == "longest":
        return max(allc, key=lambda c: c[0])[1]
    if policy == "vote":
        top = max(c[0] for c in allc)
        near = [c for c in allc if c[0] >= top - 1]
        votes = collections.Counter(tuple(c[1][:2]) for c in near)
        return max(near, key=lambda c: (votes[tuple(c[1][:2])], c[0]))[1]
    if policy in WEIGHT:
        # The candidates' prefix tree: a path's score is the summed weight of
        # the candidates sharing each of its prefixes (the expected tokens
        # right if each candidate is right with odds as its weight); every
        # path is a candidate's continuation, the best one is taken.
        f = WEIGHT[policy]
        w = [f(c[0]) * (2 if k == 0 and own[0] else 1) for k, c in enumerate(allc)]
        best_s, best_c = -1.0, []
        for c in allc:
            score = 0.0
            for d in range(min(len(c[1]), K)):
                score += sum(wk for wk, c2 in zip(w, allc) if c2[1][:d + 1] == c[1][:d + 1])
            if score > best_s:
                best_s, best_c = score, c[1]
        return best_c
    return max(allc, key=lambda c: right(c[1], truth))[1]

for t, i in order:
    if i >= len(recs[t]):
        continue
    r = recs[t][i]
    q = stats[t][min(3, i * 4 // len(recs[t]))]
    seq = r["prompt_ids"] + [x for _, ids in r["chunks"] for x in ids]
    own_idx, done = {}, 0
    pos = len(r["prompt_ids"]) + len(r["chunks"][0][1])
    for _, ids in r["chunks"][1:]:
        a, acc = pos - 1, len(ids) - 1
        index_add(own_idx, seq, done, a); done = a
        best = [acc] * (len(POL) + 1)
        for j in CUTS:
            if j > acc or a + j >= len(seq):
                continue
            idx = own_idx if j == 0 else dict(own_idx)
            if j:
                index_add(idx, seq, a, a + j)
            own = lookup(idx, seq, a + j)
            truth = seq[a + j + 1:]
            got = j + right(own[1][:K - j], truth) if own[0] else 0
            best[0] = max(best[0], min(got, K))
            cands = [lookup(ri, seq, a + j, rs) for rs, ri in reversed(rows)]
            for p, policy in enumerate(POL):
                if policy == "anchor-only":
                    cont = pick("own-first", own, cands if j == 0 else [], truth)
                else:
                    cont = pick(policy, own, cands, truth)
                got = j + right(cont[:K - j], truth) if cont else 0
                best[p + 1] = max(best[p + 1], min(got, K))
        for p in range(len(POL) + 1):
            q[p] += best[p] - acc
        pos += len(ids)
        STEPS[(t, min(3, i * 4 // len(recs[t])))] += 1
    ri = {}; index_add(ri, seq, 0, len(seq))
    rows.append((seq, ri)); rows[:] = rows[-R:]
for t in tasks:
    for p, policy in enumerate(POL):
        print(t, f"R={R} {policy:9s} increment by quarter:",
              [round((stats[t][k][p + 1] - stats[t][k][0]) / max(STEPS[(t, k)], 1), 3) for k in range(4)])
