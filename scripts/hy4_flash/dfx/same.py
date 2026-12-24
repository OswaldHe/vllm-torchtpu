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
"""Greedy outputs of two runs, prompt by prompt: identical, or the first
differing token. Usage: same.py A.jsonl B.jsonl"""
import json, sys
def load(p):
    out = {}
    for line in open(p):
        r = json.loads(line)
        out[r["id"]] = [t for _, ids in r["chunks"] for t in ids]
    return out
a, b = load(sys.argv[1]), load(sys.argv[2])
same = diff = 0; firsts = []
for k in a:
    if k not in b: continue
    x, y = a[k], b[k]
    if x == y: same += 1; continue
    diff += 1
    i = next((i for i, (p, q) in enumerate(zip(x, y)) if p != q), min(len(x), len(y)))
    firsts.append((k, i, len(x), len(y)))
print(f"{sys.argv[2].split('/')[-1]}: {same} identical, {diff} differ", firsts[:4])
