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
"""SC token-memory events and TensorCore idle gaps (> 3 us) inside each
drafter program run on TPU 0. Usage: tools_gaps.py DIR [RUNS]"""
import glob, json, sys
from xprof.convert import raw_to_tool_data as r
d = sys.argv[1]; runs = int(sys.argv[2]) if len(sys.argv) > 2 else 3
pbs = sorted(glob.glob(d + "/**/*.xplane.pb", recursive=True))
pb = [p for p in pbs if "rank0" in p or "rank_0" in p] or pbs
data, _ = r.xspace_to_tool_data(pb[:1], "trace_viewer", {})
t = json.loads(data) if isinstance(data, (str, bytes)) else data
pn, tn = {}, {}
for e in t["traceEvents"]:
    if e.get("ph") == "M" and e.get("name") == "process_name": pn[e["pid"]] = e["args"]["name"]
    if e.get("ph") == "M" and e.get("name") == "thread_name": tn[(e["pid"], e["tid"])] = e["args"]["name"]
X = [e for e in t["traceEvents"] if e.get("ph") == "X" and pn.get(e["pid"]) == "/device:TPU:0"]
mods = [e for e in X if "draft_and_sample" in e["name"] and tn.get((e["pid"], e.get("tid"))) == "XLA Modules"]
ops = sorted([e for e in X if tn.get((e["pid"], e.get("tid"))) == "XLA Ops"], key=lambda e: e["ts"])
for m in mods[-runs:]:
    a, b = m["ts"], m["ts"] + m["dur"]
    inside = [e for e in ops if a <= e["ts"] < b]
    print(f"== drafter run {m['dur']:.0f} us, {len(inside)} ops")
    for e in inside:
        if "token_memory" in e["name"] or "sc" in e["name"].split(".")[0][-3:]:
            print(f"  +{e['ts'] - a:7.1f} {e['dur']:7.1f}  {e['name']}")
    cur, gaps = a, []
    for e in inside:
        if e["ts"] - cur > 3: gaps.append((cur - a, e["ts"] - cur, e["name"]))
        cur = max(cur, e["ts"] + e["dur"])
    print("  idle gaps (at, us, next op):", [(round(x), round(y, 1), n) for x, y, n in gaps])
    print(f"  busy {sum(e['dur'] for e in inside):.0f} us (with overlap)")
