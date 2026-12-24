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
"""Tokens per verify step (c1) by request order in the run, relative to a
run without online learning: does the learned state (memory rates,
drafter calibration) raise acceptance as the server sees more requests?
Usage: learn2.py BASE TAG..."""
import json, sys
BINS = [(0, 5), (5, 15), (15, 40), (40, 100)]
def per_request(tag, task):
    out = {}
    for line in open(f"out/{tag}c1_{task}.jsonl"):
        r = json.loads(line)
        sizes = [len(ids) for _, ids in r["chunks"][1:]]
        out[r["id"]] = (sum(sizes), len(sizes))
    return out
base = sys.argv[1]
print("| run | task | " + " | ".join(f"req {a}-{b - 1}" for a, b in BINS) + " |")
print("| --- | --- | " + " | ".join("---:" for _ in BINS) + " |")
for task in ("code", "json", "write"):
    b = per_request(base, task)
    for tag in sys.argv[1:]:
        t = per_request(tag, task)
        cells = []
        for lo, hi in BINS:
            ids = [f"{task}-{i}" for i in range(lo, hi)]
            tok = sum(t[i][0] for i in ids); steps = sum(t[i][1] for i in ids)
            btok = sum(b[i][0] for i in ids); bsteps = sum(b[i][1] for i in ids)
            cells.append(f"{tok / steps:.2f} (x{(tok / steps) / (btok / bsteps):.2f})")
        print(f"| {tag} | {task} | " + " | ".join(cells) + " |")
