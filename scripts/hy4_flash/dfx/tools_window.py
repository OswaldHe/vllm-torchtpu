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
"""TensorCore ops of the last drafter run on TPU 0 between offsets A and B
(us), in order, plus all SparseCore-plane events then. Usage:
tools_window.py DIR A B"""
import glob, json, sys
from xprof.convert import raw_to_tool_data as r
d, lo, hi = sys.argv[1], float(sys.argv[2]), float(sys.argv[3])
pbs = sorted(glob.glob(d + "/**/*.xplane.pb", recursive=True))
pb = [p for p in pbs if "rank0" in p or "rank_0" in p] or pbs
data, _ = r.xspace_to_tool_data(pb[:1], "trace_viewer", {})
t = json.loads(data) if isinstance(data, (str, bytes)) else data
pn, tn = {}, {}
for e in t["traceEvents"]:
    if e.get("ph") == "M" and e.get("name") == "process_name": pn[e["pid"]] = e["args"]["name"]
    if e.get("ph") == "M" and e.get("name") == "thread_name": tn[(e["pid"], e["tid"])] = e["args"]["name"]
X = [e for e in t["traceEvents"] if e.get("ph") == "X"]
m = [e for e in X if "draft_and_sample" in e["name"] and pn.get(e["pid"]) == "/device:TPU:0" and tn.get((e["pid"], e.get("tid"))) == "XLA Modules"][-1]
a = m["ts"]
for e in sorted(X, key=lambda e: e["ts"]):
    off = e["ts"] - a
    p = pn.get(e["pid"], "")
    if lo <= off < hi and ("TPU:0" in p) and (tn.get((e["pid"], e.get("tid"))) == "XLA Ops" or "SparseCore" in p):
        print(f"+{off:7.1f} {e['dur']:7.1f}  {p[-14:]:>14} {tn.get((e['pid'], e.get('tid')), '')[:16]:>16}  {e['name'][:60]}")
