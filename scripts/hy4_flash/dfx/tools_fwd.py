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
"""Durations of the target forward program on TPU 0 and, for the median
one, its top ops. Usage: tools_fwd.py DIR [N]"""
import collections, glob, json, re, statistics, sys
from xprof.convert import raw_to_tool_data as r
d = sys.argv[1]; top = int(sys.argv[2]) if len(sys.argv) > 2 else 25
pbs = sorted(glob.glob(d + "/**/*.xplane.pb", recursive=True))
pb = [p for p in pbs if "rank0" in p or "rank_0" in p] or pbs
data, _ = r.xspace_to_tool_data(pb[:1], "trace_viewer", {})
t = json.loads(data) if isinstance(data, (str, bytes)) else data
pn, tn = {}, {}
for e in t["traceEvents"]:
    if e.get("ph") == "M" and e.get("name") == "process_name": pn[e["pid"]] = e["args"]["name"]
    if e.get("ph") == "M" and e.get("name") == "thread_name": tn[(e["pid"], e["tid"])] = e["args"]["name"]
X = [e for e in t["traceEvents"] if e.get("ph") == "X" and pn.get(e["pid"]) == "/device:TPU:0"]
mods = [e for e in X if "custom_kernel" in e["name"] and tn.get((e["pid"], e.get("tid"))) == "XLA Modules"]
print("forward us:", sorted(round(e["dur"]) for e in mods))
ops = [e for e in X if tn.get((e["pid"], e.get("tid"))) == "XLA Ops"]
mods.sort(key=lambda e: e["dur"])
m = mods[len(mods) // 2]
a, b = m["ts"], m["ts"] + m["dur"]
agg = collections.defaultdict(float)
for e in ops:
    if a <= e["ts"] < b:
        name = re.sub(r"\.\d+", ".#", e["name"])
        agg[name] += e["dur"]
print(f"median forward {m['dur']:.0f} us; ops by base name:")
for n, v in sorted(agg.items(), key=lambda x: -x[1])[:top]:
    print(f"  {v:8.1f} us  {n}")
