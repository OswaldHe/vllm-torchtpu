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
"""Re-score c1 runs without the client's warm-up repeats.

Usage: rescore.py TAG...   (from dfx/)
The client warms up on the first 2 prompts and then measures them again as
requests 0 and 1: a build that remembers other requests' texts sees those two
as repeats. Per task: tokens per verify step (stream) and median TPOT over
requests 2-99, and the same over requests 0-1 apart.
"""
import json
import sys

import numpy as np


def score(recs):
    steps, toks, tpot = 0, 0, []
    for r in recs:
        ch = r["chunks"]
        if len(ch) < 2:
            continue
        n = sum(len(ids) for _, ids in ch[1:])
        steps += len(ch) - 1
        toks += n
        tpot.append(1000 * (ch[-1][0] - ch[0][0]) / n)
    return toks / steps, float(np.median(tpot))


print("| run | task | req 2-99 tok/step | req 2-99 TPOT ms | req 0-1 tok/step |")
print("| --- | --- | ---: | ---: | ---: |")
CONC = "c8" if sys.argv[1] == "--c8" else "c1"
for tag in [t for t in sys.argv[1:] if t != "--c8"]:
    for task in ("code", "json", "write"):
        try:
            recs = [json.loads(l) for l in open(f"out/{tag}{CONC}_{task}.jsonl")]
        except FileNotFoundError:
            continue
        idx = {int(r["id"].split("-")[1]): r for r in recs}
        rest = [r for i, r in idx.items() if i >= 2]
        first = [r for i, r in idx.items() if i < 2]
        a, t = score(rest)
        b, _ = score(first)
        print(f"| {tag} | {task} | {a:.2f} | {t:.3f} | {b:.2f} |")
