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
"""Oracle and fixed splice points on a run's c1 streams: a step's drafter
prefix of j tokens (right while j <= the run's accepted drafts when the
drafter was taken), then the memory continuation looked up at anchor + j.
Reports tokens/step over the run's for j = D only and for the best j in a set.
Usage: sim_splice.py TAG"""
import json, sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from simlib import index_add, lookup, right
K = int(os.environ.get("SIM_K", 13))
TAG = sys.argv[1]
for task in ("code", "json"):
    recs = [json.loads(l) for l in open(f"out/{TAG}c1_{task}.jsonl")]
    sets = {"j in 3,5": [3, 5], "j in 1..6": list(range(1, 7))}
    gain = {k: 0 for k in sets}; steps = 0
    for r in recs:
        seq = r["prompt_ids"] + [t for _, ids in r["chunks"] for t in ids]
        own = {}; done = 0
        pos = len(r["prompt_ids"]) + len(r["chunks"][0][1])
        for _, ids in r["chunks"][1:]:
            a = pos - 1; acc = len(ids) - 1; steps += 1
            index_add(own, seq, done, a); done = a
            best = {}
            for j in range(8):
                if j > acc or a + j >= len(seq):
                    continue
                idx = own if j == 0 else dict(own)
                if j: index_add(idx, seq, a, a + j)
                n, cont = lookup(idx, seq, a + j)
                best[j] = j + right(cont[:K - j], seq[a + j + 1:])
            for name, js in sets.items():
                got = max([best[j] for j in js if j in best] + [0])
                gain[name] += max(0, min(got, K) - acc)
            pos += len(ids)
    print(task, {k: round(v / steps, 3) for k, v in gain.items()})
