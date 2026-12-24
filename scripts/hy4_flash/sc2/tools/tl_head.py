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
"""TC ops (>= MIN us) from a target step's start to its Nth gated-output
all-reduce (median-length decode module). Usage: tl_head.py DIR N [MIN_US]"""
import glob, json, sys
from xprof.convert import raw_to_tool_data as r
d, n = sys.argv[1], int(sys.argv[2])
mn = float(sys.argv[3]) if len(sys.argv) > 3 else 0.5
pbs = sorted(glob.glob(d + "/**/*.xplane.pb", recursive=True))
pb = [p for p in pbs if "rank0" in p] or pbs
data, _ = r.xspace_to_tool_data(pb[:1], "trace_viewer", {})
t = json.loads(data) if isinstance(data, (str, bytes)) else data
names = {}
for e in t["traceEvents"]:
    if e.get("ph") == "M" and e.get("name") in ("process_name", "thread_name"):
        names[(e.get("pid"), e.get("tid") if e["name"] == "thread_name" else None)] = e["args"]["name"]
ev = [e for e in t["traceEvents"] if e.get("ph") == "X"]
def lane(e): return names.get((e["pid"], None)), names.get((e["pid"], e.get("tid")))
ops_all = sorted((e for e in ev if lane(e) == ("/device:TPU:0", "XLA Ops")), key=lambda e: e["ts"])
mods = []
for m in ev:
    if lane(m) == ("/device:TPU:0", "XLA Modules") and "custom_kernel" in m["name"] and m["dur"] > 3000:
        mo = [e for e in ops_all if m["ts"] <= e["ts"] < m["ts"] + m["dur"]]
        if not any("t1024" in e["name"] for e in mo):
            mods.append((m["dur"], m["ts"], mo))
mods.sort(key=lambda x: x[0])
_, ts, mo = mods[len(mods) // 2]
bars = [e for e in ev if e["name"] == "barrier-cores"]
g = [i for i, e in enumerate(mo) if e["name"].startswith("mla_gated_output")]
t0 = ts + sum(x["dur"] for x in bars if ts - 1 <= x["ts"] < ts + 5)
for e in mo[: g[n] + 1]:
    if e["dur"] >= mn and e["ts"] >= t0 - 1:
        print(f"{e['ts'] - t0:8.1f} {e['ts'] + e['dur'] - t0:8.1f} {e['dur']:7.1f}  {e['name'][:70]}")
