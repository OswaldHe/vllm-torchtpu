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
"""Compare two bench tags (e.g. k54 vs k56) config by config."""
import os
KIT = os.environ.get("HY4_KIT") or os.path.abspath(
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../..")
)

import glob
import json
import re
import sys

base, new = sys.argv[1], sys.argv[2]
root = f"{KIT}/bench_hy4"


def load(tag):
    out = {}
    for f in glob.glob(f"{root}/*{tag}c*.json"):
        m = re.search(rf"isl(\d+)_osl1024_c(\d+){tag}(c\d+[ab])\.json", f)
        if not m:
            continue
        d = json.load(open(f))
        out[(int(m.group(1)), m.group(3))] = d
    return out


a, b = load(base), load(new)
print(f"{'config':>12} | {'out tok/s':>17} | {'TTFT med ms':>15} | {'TPOT med ms':>17} | delta")
for key in sorted(set(a) & set(b)):
    x, y = a[key], b[key]
    tp = (y["output_throughput"], x["output_throughput"])
    tt = (y["median_ttft_ms"], x["median_ttft_ms"])
    tpot = (y["median_tpot_ms"], x["median_tpot_ms"])
    name = f"{key[0] // 1024}k {key[1]}"
    print(
        f"{name:>12} | {tp[1]:7.1f} -> {tp[0]:7.1f} | {tt[1]:5.0f} -> {tt[0]:5.0f} | "
        f"{tpot[1]:6.2f} -> {tpot[0]:6.2f} | thr {100 * (tp[0] / tp[1] - 1):+.1f}%, "
        f"TPOT {100 * (tpot[0] / tpot[1] - 1):+.1f}%"
    )
