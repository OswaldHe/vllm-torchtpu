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
"""sim_corpus2.py with one n-gram index over all earlier requests' texts
(mixed tasks, latest occurrence of the longest suffix), as a hash table
holding the last CAP tokens would give. Usage: sim_corpus3.py TAG CAP"""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from simlib import index_add, lookup, right, K
TAG, CAP = sys.argv[1], int(sys.argv[2])
CUTS = (0, 3, 5, 7)
tasks = ("code", "json", "write")
recs = {t: [json.loads(l) for l in open(f"out/{TAG}c1_{t}.jsonl")] for t in tasks}
order = [(t, i) for i in range(100) for t in tasks]
corpus, cidx = [], {}
stats = {t: [[0.0, 0.0, 0] for _ in range(4)] for t in tasks}
for t, i in order:
    r = recs[t][i]
    q = stats[t][min(3, i * 4 // len(recs[t]))]
    seq = r["prompt_ids"] + [x for _, ids in r["chunks"] for x in ids]
    own, done = {}, 0
    pos = len(r["prompt_ids"]) + len(r["chunks"][0][1])
    lo = max(0, len(corpus) - CAP)
    for _, ids in r["chunks"][1:]:
        a, acc = pos - 1, len(ids) - 1
        index_add(own, seq, done, a); done = a
        best_own = best_both = acc
        for j in CUTS:
            if j > acc or a + j >= len(seq):
                continue
            idx = own if j == 0 else dict(own)
            if j:
                index_add(idx, seq, a, a + j)
            n, cont = lookup(idx, seq, a + j)
            truth = seq[a + j + 1:]
            got = j + right(cont[:K - j], truth) if n else 0
            best_own = max(best_own, min(got, K))
            if not n:
                n2, c2 = 0, []
                for m in range(8, 1, -1):
                    if a + j - m + 1 < 0: continue
                    e = cidx.get(tuple(seq[a + j - m + 1:a + j + 1]))
                    if e is not None and e >= lo:
                        n2, c2 = m, corpus[e + 1:e + 1 + K]; break
                if n2:
                    got = j + right(c2[:K - j], truth)
            best_both = max(best_both, min(got, K))
        q[0] += best_own - acc; q[1] += best_both - acc; q[2] += 1
        pos += len(ids)
    start = len(corpus); corpus.extend(seq + [-1])
    index_add(cidx, corpus, start, len(corpus) - 1)
for t in tasks:
    print(t, f"CAP={CAP} shared increment by quarter:",
          [round((b - o) / n, 3) for o, b, n in stats[t]])
