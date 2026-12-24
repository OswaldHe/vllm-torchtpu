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
"""Top XLA ops (by mean duration per module run) inside the modules whose
name contains PATTERN on TPU 0. Usage: tools_inmod.py DIR PATTERN [N]"""
import collections, glob, json, sys
from xprof.convert import raw_to_tool_data as r
d, pat = sys.argv[1], sys.argv[2]; top = int(sys.argv[3]) if len(sys.argv) > 3 else 15
pbs = sorted(glob.glob(d + "/**/*.xplane.pb", recursive=True))
pb = [p for p in pbs if "rank0" in p or "rank_0" in p] or pbs
data, _ = r.xspace_to_tool_data(pb[:1], "trace_viewer", {})
t = json.loads(data) if isinstance(data, (str, bytes)) else data
pn, tn = {}, {}
for e in t["traceEvents"]:
    if e.get("ph") == "M" and e.get("name") == "process_name": pn[e["pid"]] = e["args"]["name"]
    if e.get("ph") == "M" and e.get("name") == "thread_name": tn[(e["pid"], e["tid"])] = e["args"]["name"]
X = [e for e in t["traceEvents"] if e.get("ph") == "X" and pn.get(e["pid"]) == "/device:TPU:0"]
mods = [e for e in X if tn.get((e["pid"], e.get("tid"))) == "XLA Modules" and pat in e["name"]]
ops = [e for e in X if tn.get((e["pid"], e.get("tid"))) == "XLA Ops"]
tot = collections.defaultdict(float)
for m in mods:
    for o in ops:
        if m["ts"] <= o["ts"] < m["ts"] + m["dur"]:
            tot[o["name"]] += o["dur"]
n = max(len(mods), 1)
print(f"{len(mods)} runs, mean {sum(m['dur'] for m in mods) / n:.1f} us")
for k, v in sorted(tot.items(), key=lambda kv: -kv[1])[:top]:
    print(f"{v / n:9.1f} us  {k[:90]}")
