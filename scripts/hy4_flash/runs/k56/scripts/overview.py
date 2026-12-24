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
    for phase in sys.argv[1:]:
        pb = sorted(glob.glob(f"{KIT}/runs/{run}/prof/{phase}/plugins/profile/*/rank0_*.xplane.pb"))[0]
        data, _ = r.xspace_to_tool_data([pb], "overview_page", {})
        d = json.loads(data) if isinstance(data, (str, bytes)) else data
        found = {}
        def walk(x):
            if isinstance(x, dict):
                for k, v in x.items():
                    if isinstance(k, str) and any(s in k for s in ("flop", "mxu", "memory_bw", "hbm", "duty")) and not isinstance(v, (dict, list)):
                        found[k] = v
                    walk(v)
                if "p" in x and isinstance(x["p"], dict):
                    for k, v in x["p"].items():
                        if any(s in k for s in ("flop", "mxu", "memory_bw", "hbm", "duty")):
                            found[k] = v
            elif isinstance(x, list):
                for v in x: walk(v)
        walk(d)
        print(run, phase, {k: found[k] for k in sorted(found)})
