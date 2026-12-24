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
keys = ["completed","duration","request_throughput","output_throughput","total_token_throughput",
        "mean_ttft_ms","median_ttft_ms","p99_ttft_ms","mean_tpot_ms","median_tpot_ms","p99_tpot_ms","median_itl_ms","p99_itl_ms"]
for f in sys.argv[1:]:
    d = json.load(open(f))
    print(f.split("/")[-1], {k: round(d[k], 2) for k in keys if k in d}, "failed=", d.get("failed", "n/a"))
