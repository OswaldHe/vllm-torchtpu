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
"""Per-config verify step time (median/mean ITL: one streamed chunk per DFly
step), acceptance and tok/s of bench_t runs, side by side.
Usage: steptime.py TEMP TAG [TAG...]; TEMP "s" reads bench.sh's sampled runs."""
import os
KIT = os.environ.get("HY4_KIT") or os.path.abspath(
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
)
import json, sys
temp, tags = sys.argv[1], sys.argv[2:]
specs = [(1024, 1), (1024, 8), (1024, 32), (8192, 1), (8192, 8), (16384, 1), (16384, 8), (32768, 1), (32768, 8)]
print(f"{'cfg':12}" + "".join(f"| {t:>8} medITL meanITL  acc   tok/s  TTFT " for t in tags))
for isl, c in specs:
    row = f"{isl // 1024:>3}k c{c:<5}  "
    base = None
    for t in tags:
        try:
            name = f"isl{isl}_osl1024_c{c}{t}" if temp == "s" else f"t{temp}_isl{isl}_c{c}{t}"
            r = json.load(open(f"{KIT}/bench_hy4/{name}.json"))
        except FileNotFoundError:
            row += "| " + " " * 44; continue
        m = r["median_itl_ms"]
        d = "" if base is None else f"{100 * (m / base - 1):+5.1f}%"
        base = base or m
        row += f"| {m:6.2f} {r['mean_itl_ms']:6.2f} {r['spec_decode_acceptance_length']:5.2f} {r['output_throughput']:7.1f} {r['median_ttft_ms']:7.1f} {d:7}"
    print(row)
