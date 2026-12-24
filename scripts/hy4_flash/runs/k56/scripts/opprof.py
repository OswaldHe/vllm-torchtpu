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
import os
KIT = os.environ.get("HY4_KIT") or os.path.abspath(
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../..")
)
import glob, json, sys
from xprof.convert import raw_to_tool_data as r
for run in ("k55", "k56"):
    pb = sorted(glob.glob(f"{KIT}/runs/{run}/prof/{sys.argv[1]}/plugins/profile/*/rank0_*.xplane.pb"))[0]
    data, _ = r.xspace_to_tool_data([pb], "op_profile", {})
    d = json.loads(data) if isinstance(data, (str, bytes)) else data
    root = d.get("byProgram") or d.get("byCategory")
    print(run, list(d.keys()))
    def show(node, depth=0, limit=6):
        m = node.get("metrics", {})
        print("  " * depth, node.get("name"), {k: (round(v, 4) if isinstance(v, float) else v) for k, v in m.items() if k in ("flops", "bandwidthUtils", "rawTime", "memoryBandwidth", "rawFlops", "rawBytesAccessedArray", "bf16Flops")})
        if depth < 1:
            for c in node.get("children", [])[:limit]:
                show(c, depth + 1)
    show(d["byProgramExcludeIdle"])
