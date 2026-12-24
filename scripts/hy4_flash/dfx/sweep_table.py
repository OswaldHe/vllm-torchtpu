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
"""c1 sweep rows of two tags: output tok/s, median TTFT and TPOT, acceptance length (tokens a step)."""
import os
KIT = os.environ.get("HY4_KIT") or os.path.abspath(
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
)
import json, os, sys
B = f"{KIT}/bench_hy4"
def row(path):
    if not os.path.exists(path):
        return None
    r = json.load(open(path))
    acc = r.get("spec_decode_acceptance_length")
    return (r["output_throughput"], r["median_ttft_ms"], r["median_tpot_ms"], acc)
names = [("sonnet 1k / 1k", "sonnet_isl1024_c1.json"), ("sonnet 8k / 1k", "sonnet_isl8192_c1.json"),
         ("sonnet 16k / 1k", "sonnet_isl16384_c1.json"), ("sonnet 32k / 1k", "sonnet_isl32768_c1.json"),
         ("Spec-Bench", None), ("math reasoning, thinking on", "think_math_c1.json")]
for label, f in names:
    cells = []
    for tag in sys.argv[1:]:
        p = f"{B}/sweep_{tag}/{f}" if f else f"{B}/specbench_c1_sweep_{tag}.json"
        cells.append(row(p))
    print(label, " | ".join("-" if c is None else f"{c[0]:.0f} tok/s, TTFT {c[1]:.0f}, TPOT {c[2]:.2f}, acc {c[3] or 0:.2f}" for c in cells))
