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
"""Paired comparison of two runs on the same prompts.

Usage: pairscore.py BASE NEW [--conc c1|c8] [--tasks code,jsonx,json,write]  (from dfx/,
with the kit's venv Python: it needs numpy)
Per task: tokens per verify step and median TPOT of each run, the mean of
the per-request ratios NEW/BASE with a bootstrap 95% interval, the ratio by
request quarter (a learner's gain should grow over the run), and how many
outputs are identical.
"""

import argparse
import json

import numpy as np


def per_request(path):
    out = {}
    with open(path) as f:
        for line in f:
            r = json.loads(line)
            ch = r["chunks"]
            if len(ch) < 2:
                continue
            n = sum(len(ids) for _, ids in ch[1:])
            out[r["id"]] = (
                n / (len(ch) - 1),
                1000 * (ch[-1][0] - ch[0][0]) / n,
                [t for _, ids in ch for t in ids],
            )
    return out


def boot(x, rng):
    m = [rng.choice(x, len(x)).mean() for _ in range(2000)]
    return np.percentile(m, [2.5, 97.5])


ap = argparse.ArgumentParser()
ap.add_argument("base")
ap.add_argument("new")
ap.add_argument("--conc", default="c1")
ap.add_argument("--tasks", default="code,jsonx,json,write")
a = ap.parse_args()
rng = np.random.default_rng(0)
print(
    f"| {a.conc} | task | tok/step {a.base} -> "
    f"{a.new} | TPOT ms | tok/step ratio (95% CI) "
    "| TPOT ratio (95% CI) | tok/step ratio by quarter | identical |"
)
print("| --- | --- | --- | --- | --- | --- | --- | --- |")
for task in a.tasks.split(","):
    try:
        b = per_request(f"out/{a.base}{a.conc}_{task}.jsonl")
        n = per_request(f"out/{a.new}{a.conc}_{task}.jsonl")
    except FileNotFoundError:
        continue
    ids = sorted(set(b) & set(n), key=lambda s: int(s.split("-")[-1]))
    acc = np.array([n[i][0] / b[i][0] for i in ids])
    tpot = np.array([n[i][1] / b[i][1] for i in ids])
    same = sum(n[i][2] == b[i][2] for i in ids)
    q = np.array_split(acc, 4)
    lo, hi = boot(acc, rng)
    tlo, thi = boot(tpot, rng)
    print(
        f"| | {task} | {np.mean([b[i][0] for i in ids]):.2f} "
        f"-> {np.mean([n[i][0] for i in ids]):.2f}"
        f" | {np.median([b[i][1] for i in ids]):.3f} "
        f"-> {np.median([n[i][1] for i in ids]):.3f}"
        f" | {acc.mean():.3f} ({lo:.3f}-{hi:.3f}) | "
        f"{tpot.mean():.3f} ({tlo:.3f}-{thi:.3f})"
        f" | {' '.join(f'{x.mean():.3f}' for x in q)} | {same}/{len(ids)} |"
    )
