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
import json, sys
tag = sys.argv[1]
print("| Input / output | Concurrency | Requests | Output tok/s | Total tok/s | TTFT (ms) | TPOT (ms) | E2E (s) |")
print("| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
for isl, c in [(1024, 1), (1024, 8), (1024, 32), (1024, 64), (8192, 1), (8192, 8), (8192, 16), (8192, 32)]:
    d = json.load(open(f"bench_hy4/isl{isl}_osl1024_c{c}_{tag}.json"))
    print(f"| {isl // 1024}k / 1k | {c} | {d['completed']} | {d['output_throughput']:.0f} | {d['total_token_throughput']:.0f} | "
          f"{d['median_ttft_ms']:.0f} | {d['median_tpot_ms']:.1f} | {d['median_e2el_ms'] / 1000:.1f} |")
