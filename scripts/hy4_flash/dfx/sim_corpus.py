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
"""A memory shared across requests (the same task's earlier requests, prompt
and output), on a run's c1 streams: the extra tokens per step it would add,
by request order, over the request's own memory. For each step, the best of
cuts j in {0, 3, 5, 7} (j <= the run's accepted drafts) followed by a memory
continuation of the text up to anchor + j: own memory only, or own memory
and, where it has no match, the shared one. Reports the shared memory's
increment by quarter of the request order.
Usage: sim_corpus.py TAG"""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from simlib import index_add, lookup, right, K
TAG = sys.argv[1]
CUTS = (0, 3, 5, 7)
for task in ("code", "json", "write"):
    recs = [json.loads(l) for l in open(f"out/{TAG}c1_{task}.jsonl")]
    corpus, cidx = [], {}
    quarters = [[0.0, 0.0, 0] for _ in range(4)]  # own gain, shared gain, steps
    for i, r in enumerate(recs):
        q = quarters[min(3, i * 4 // len(recs))]
        seq = r["prompt_ids"] + [t for _, ids in r["chunks"] for t in ids]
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
                    n2, cont2 = lookup(cidx, seq, a + j, corpus)
                    if n2:
                        got = j + right(cont2[:K - j], truth)
                best_both = max(best_both, min(got, K))
            q[0] += best_own - acc; q[1] += best_both - acc; q[2] += 1
            pos += len(ids)
        start = len(corpus)
        corpus.extend(seq)
        index_add(cidx, corpus, max(start, 0), len(corpus))
    print(task, "shared-memory increment per step by request quarter:",
          [round((b - o) / n, 3) for o, b, n in quarters],
          "| own-memory oracle gain:", [round(o / n, 3) for o, _, n in quarters])
