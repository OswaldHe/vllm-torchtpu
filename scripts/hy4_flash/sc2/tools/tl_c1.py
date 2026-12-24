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
import glob, json, sys
from xprof.convert import raw_to_tool_data as r
d = sys.argv[1]; key = sys.argv[2]; nth = int(sys.argv[3]); before = int(sys.argv[4]); count = int(sys.argv[5])
pbs = sorted(glob.glob(d + "/**/*.xplane.pb", recursive=True))
pb = [p for p in pbs if "rank0" in p] or pbs
data, _ = r.xspace_to_tool_data(pb[:1], "trace_viewer", {})
t = json.loads(data) if isinstance(data, (str, bytes)) else data
names = {}
for e in t["traceEvents"]:
    if e.get("ph") == "M" and e.get("name") in ("process_name", "thread_name"):
        names[(e.get("pid"), e.get("tid") if e["name"] == "thread_name" else None)] = e["args"]["name"]
ev = [e for e in t["traceEvents"] if e.get("ph") == "X"]
dev = [e for e in ev if names.get((e["pid"], None)) == "/device:TPU:0"]
mods = sorted((e["ts"], e["ts"] + e["dur"], e["name"]) for e in dev if names.get((e["pid"], e.get("tid"))) == "XLA Modules" and "custom_kernel" in e["name"])
ops = sorted((e for e in dev if names.get((e["pid"], e.get("tid"))) == "XLA Ops"), key=lambda e: e["ts"])
a, b, _ = sorted(mods, key=lambda m: m[1] - m[0])[len(mods) // 2 + len(mods) // 4]
mo = [e for e in ops if a <= e["ts"] < b]
eg = [i for i, e in enumerate(mo) if key in e["name"]]
i0 = eg[nth]
for e in mo[max(i0 - before, 0):i0 + count]:
    print(f"{e['ts']-mo[i0]['ts']:7.1f} {e['dur']:7.1f} {e['name'][:70]}")
busy = 0; last = a
for e in mo:
    s, f = e["ts"], e["ts"] + e["dur"]
    if f > last:
        busy += f - max(s, last); last = f
print("module", round((b-a),1), "busy", round(busy,1), "idle", round(b-a-busy,1))
