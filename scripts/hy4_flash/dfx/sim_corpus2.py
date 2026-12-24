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
"""sim_corpus.py with one shared memory for all tasks (requests interleaved
code, json, write, code, ...) holding the last R requests' texts, each
searched as its own row (latest row first). Usage: sim_corpus2.py TAG R"""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from simlib import index_add, lookup, right, K
TAG, R = sys.argv[1], int(sys.argv[2])
CUTS = (0, 3, 5, 7)
tasks = ("code", "json", "write")
recs = {t: [json.loads(l) for l in open(f"out/{TAG}c1_{t}.jsonl")] for t in tasks}
order = [(t, i) for i in range(100) for t in tasks]
rows = []  # [(seq, idx)] of earlier requests, newest last
stats = {t: [[0.0, 0.0, 0] for _ in range(4)] for t in tasks}
for t, i in order:
    r = recs[t][i]
    q = stats[t][min(3, i * 4 // len(recs[t]))]
    seq = r["prompt_ids"] + [x for _, ids in r["chunks"] for x in ids]
    own, done = {}, 0
    pos = len(r["prompt_ids"]) + len(r["chunks"][0][1])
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
                # Longest match over the rows, the newest row on ties.
                bn, bc = 0, []
                for rs, ri in reversed(rows):
                    n2, c2 = lookup(ri, seq, a + j, rs)
                    if n2 > bn:
                        bn, bc = n2, c2
                if bn:
                    got = j + right(bc[:K - j], truth)
            best_both = max(best_both, min(got, K))
        q[0] += best_own - acc; q[1] += best_both - acc; q[2] += 1
        pos += len(ids)
    ri = {}; index_add(ri, seq, 0, len(seq))
    rows.append((seq, ri)); rows[:] = rows[-R:]
for t in tasks:
    print(t, f"R={R} shared increment by quarter:",
          [round((b - o) / n, 3) for o, b, n in stats[t]])
