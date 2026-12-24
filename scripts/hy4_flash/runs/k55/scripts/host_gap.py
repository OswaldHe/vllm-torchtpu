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
import sys
sys.path.insert(0, __import__('os').path.dirname(__import__('os').path.abspath(__file__)))
from trace_load import load
ev = load(sys.argv[1])["traceEvents"]; step = int(sys.argv[2]); thr = float(sys.argv[3]) if len(sys.argv) > 3 else 40
names = {}
for e in ev:
    if e.get("ph") == "M" and e.get("name") == "thread_name":
        names[(str(e["pid"]), str(e["tid"]))] = e["args"]["name"]
on = lambda e, tid: e.get("ph") == "X" and str(e.get("pid")) == "3" and str(e.get("tid")) == str(tid)
mods = sorted((e for e in ev if on(e, 2)), key=lambda e: float(e["ts"]))
fw = [m for m in mods if "custom_kernel_custom_kernel" in m["name"]]
prev, cur = fw[step - 1], fw[step]
a = float(prev["ts"]) + float(prev["dur"])
ops = sorted(float(e["ts"]) for e in ev if on(e, 3) and float(e["ts"]) >= float(cur["ts"]))
b = ops[0]
print(f"window: prev forward end -> first op of step {step}: {b-a:.1f} us")
for x in mods:
    if a <= float(x["ts"]) < b: print(f"  device {float(x['ts'])-a:8.1f} +{float(x['dur']):7.1f}  {x['name'][:60]}")
rows = []
for e in ev:
    if e.get("ph") != "X" or str(e.get("pid")) == "3": continue
    s, d = float(e["ts"]), float(e.get("dur", 0))
    if d >= thr and s >= a - 200 and s < b:
        t = names.get((str(e["pid"]), str(e["tid"])), str(e["tid"]))
        if t.startswith("Grpc"): continue
        rows.append((s - a, d, t[:22], e["name"][:95]))
for r in sorted(rows):
    print(f"  {r[0]:8.1f} +{r[1]:8.1f}  {r[2]:22s} {r[3]}")
