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
"""TC ops (>= MIN us) and SparseCore events in one DSA layer of a target step.
Usage: tl_layer.py DIR START_KEY END_KEY NTH [MIN_US] [MODULE_RANK]
The window runs from the NTH op whose name holds START_KEY to the end of the
last END_KEY op before the next START_KEY op."""
import glob, json, sys
from xprof.convert import raw_to_tool_data as r
d, sk, ek, nth = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])
mn = float(sys.argv[5]) if len(sys.argv) > 5 else 1.0
rank = float(sys.argv[6]) if len(sys.argv) > 6 else 0.75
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
mods = sorted((e["ts"], e["ts"] + e["dur"], e["name"]) for e in ev if lane(e) == ("/device:TPU:0", "XLA Modules") and "custom_kernel" in e["name"] and e["dur"] > 3000)
a, b, mname = sorted(mods, key=lambda m: m[1] - m[0])[min(int(len(mods) * rank), len(mods) - 1)]
ops = sorted((e for e in ev if lane(e) == ("/device:TPU:0", "XLA Ops") and a <= e["ts"] < b), key=lambda e: e["ts"])
starts = [i for i, e in enumerate(ops) if sk in e["name"]]
i0 = starts[nth]
i1 = starts[nth + 1] if nth + 1 < len(starts) else len(ops)
ends = [i for i in range(i0, i1) if ek in ops[i]["name"]]
w0 = ops[i0]["ts"]; w1 = max(ops[i]["ts"] + ops[i]["dur"] for i in ends) if ends else ops[i1 - 1]["ts"]
print(f"module {mname[:60]} {(b - a) / 1000:.2f} ms; window {w1 - w0:.1f} us")
rows = []
for e in ops[i0:i1]:
    if e["ts"] > w1: break
    if e["dur"] >= mn: rows.append((e["ts"] - w0, e["dur"], "TC", e["name"]))
for e in ev:
    p, th = lane(e)
    if p and "SparseCore" in p and th in ("TEC 0",) and e["ts"] + e["dur"] > w0 and e["ts"] < w1:
        rows.append((e["ts"] - w0, e["dur"], p.split()[-2] + p.split()[-1], e["name"]))
for s, du, who, n in sorted(rows):
    print(f"{s:8.1f} {s + du:8.1f} {du:7.1f}  {who:12} {n[:70]}")
