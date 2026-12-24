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
"""Calibrate the request-scope suffix memory (dfx): per match length n,
P(the memory's first k proposed tokens are all right) at the observed step
boundaries, as sim_mem replays them.
Usage: python -I dfx/cal_mem.py dfx/out/TAG_TASK.jsonl [...]"""
import json, sys
from collections import defaultdict
import numpy as np
sys.path.insert(0, "dfx")
from sim_mem import SuffixIndex, correct_prefix  # noqa: E402

L = 13
stats = defaultdict(lambda: np.zeros(L + 1))
cnt = defaultdict(int)
steps = 0
for path in sys.argv[1:]:
    for line in open(path):
        r = json.loads(line)
        out = [t for _, ids in r["chunks"] for t in ids]
        if len(r["chunks"]) < 2:
            continue
        req = SuffixIndex()
        ctx = list(r["prompt_ids"]) + list(r["chunks"][0][1])
        req.extend(ctx[:-1])
        j = len(r["chunks"][0][1])
        for _, ids in r["chunks"][1:]:
            steps += 1
            truth = out[j:j + L]
            n, prop = req.propose(ctx, L)
            if n:
                m = correct_prefix(prop, truth)
                b = min(n, 8)
                cnt[b] += 1
                for k in range(1, L + 1):
                    stats[b][k] += (m >= k) and len(prop) >= k
            new = out[j:j + len(ids)]
            req.extend([ctx[-1]] + new[:-1])
            ctx += new
            j += len(ids)
print(f"steps {steps}")
for b in sorted(cnt):
    p = stats[b][1:] / cnt[b]
    print(f"n={b} share {cnt[b] / steps:5.1%} P(m>=k) " + " ".join(f"{x:.2f}" for x in p))
