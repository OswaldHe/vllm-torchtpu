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
"""Per-layer MoE imbalance across the 8 ranks in one captured phase.

For every MoE call k of every steady forward, the slowest rank's kernel time minus the ranks'
mean is time the others wait in the following all-reduce. Prints per-step totals.
Usage: scripts_imbalance.py RUN PHASE
"""
import os
KIT = os.environ.get("HY4_KIT") or os.path.abspath(
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "../..")
)
import glob, statistics, sys
sys.path.insert(0, __import__('os').path.join(__import__('os').path.dirname(__import__('os').path.abspath(__file__)), '../k55/scripts'))
from trace_load import load  # noqa: E402

run, phase = sys.argv[1], sys.argv[2]
paths = sorted(glob.glob(f"{KIT}/runs/{run}/prof/{phase}/plugins/profile/*/rank*_*.xplane.pb"))
per_rank = []
for path in paths:
    ev = load(path)["traceEvents"]
    on = lambda e, tid: e.get("ph") == "X" and str(e.get("pid")) == "3" and str(e.get("tid")) == str(tid)
    mods = sorted((e for e in ev if on(e, 2)), key=lambda e: float(e["ts"]))
    fwd = [e for e in mods if "custom_kernel_custom_kernel" in e["name"]][2:]
    steps = []
    for f in fwd:
        a, b = float(f["ts"]), float(f["ts"]) + float(f["dur"])
        ops = sorted((e for e in ev if on(e, 3) and a <= float(e["ts"]) < b), key=lambda e: float(e["ts"]))
        moe = [float(e["dur"]) for e in ops if e["name"].startswith("dense_expert_moe")]
        ar = [float(e["dur"]) for e in ops if e["name"].startswith("all_reduce")]
        steps.append((moe, ar))
    per_rank.append(steps)
    print(f"{path.split('/')[-1][:5]}: {len(steps)} steps, MoE calls/step {[len(m) for m, _ in steps][:4]}", flush=True)
n = min(len(s) for s in per_rank)
calls = min(len(r[i][0]) for r in per_rank for i in range(n))
# Persistent part: each layer's per-rank times averaged over the steps first.
persist, total, same = 0.0, 0.0, 0
for k in range(calls):
    avg = [statistics.mean(r[i][0][k] for i in range(n)) for r in per_rank]
    persist += max(avg) - statistics.mean(avg)
    slow = [max(range(len(per_rank)), key=lambda q: per_rank[q][i][0][k]) for i in range(n)]
    same += max(slow.count(q) for q in set(slow))
    total += statistics.mean(max(r[i][0][k] for r in per_rank) - statistics.mean(r[i][0][k] for r in per_rank) for i in range(n))
print(f"{calls} MoE layers x {n} steps: wait per step {total:.0f} us, of which persistent across steps {persist:.0f} us; "
      f"the layer's slowest rank repeats in {100 * same / (calls * n):.0f}% of steps")
for i in range(n):
    calls = min(len(r[i][0]) for r in per_rank)
    waits, means, maxes = [], [], []
    for k in range(calls):
        t = [r[i][0][k] for r in per_rank]
        waits.append(max(t) - statistics.mean(t)); means.append(statistics.mean(t)); maxes.append(max(t))
    ar = statistics.mean(sum(r[i][1]) for r in per_rank)
    print(f"step {i}: MoE mean-rank sum {sum(means):8.0f} us, slowest-rank sum {sum(maxes):8.0f} us, "
          f"wait {sum(waits):7.0f} us ({100 * sum(waits) / sum(means):.0f}%), all-reduce per rank {ar:8.0f} us")
