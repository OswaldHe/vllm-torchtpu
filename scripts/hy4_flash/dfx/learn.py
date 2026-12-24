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
"""Tokens per streamed chunk (one verify step's committed tokens at c1) by
output position within each request: does acceptance grow as a request
goes on? Usage: learn.py TAG... (reads out/{TAG}c1_{task}.jsonl)"""
import json, sys
BINS = [(0, 64), (64, 128), (128, 256), (256, 512), (512, 1024)]
print("| run | task | " + " | ".join(f"{a}-{b}" for a, b in BINS) + " |")
print("| --- | --- | " + " | ".join("---:" for _ in BINS) + " |")
for task in ("code", "json", "write"):
    for tag in sys.argv[1:]:
        sums = [[0, 0] for _ in BINS]
        for line in open(f"out/{tag}c1_{task}.jsonl"):
            r = json.loads(line)
            pos = 0
            for i, (_, ids) in enumerate(r["chunks"]):
                n = len(ids)
                if i > 0:  # the first chunk carries the prefill's token
                    for b, (lo, hi) in enumerate(BINS):
                        if lo <= pos < hi:
                            sums[b][0] += n; sums[b][1] += 1
                pos += n
        cells = [f"{s / c:.2f} ({c})" if c else "-" for s, c in sums]
        print(f"| {tag} | {task} | " + " | ".join(cells) + " |")
