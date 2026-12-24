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
"""SparseCore 0 events and TC call-start/call-done ops over one median step.
Usage: scsched.py DIR [MIN_US]"""
import glob, json, sys
from xprof.convert import raw_to_tool_data as r
d = sys.argv[1]; mn = float(sys.argv[2]) if len(sys.argv) > 2 else 0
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
mods = sorted((e["ts"], e["ts"] + e["dur"]) for e in ev if lane(e) == ("/device:TPU:0", "XLA Modules") and "custom_kernel" in e["name"] and e["dur"] > 3000)
a, b = sorted(mods, key=lambda m: m[1] - m[0])[len(mods) // 2]
rows = []
layer = 0
for e in sorted((e for e in ev if a <= e["ts"] < b), key=lambda e: e["ts"]):
    p, th = lane(e)
    n = e["name"]
    if (p, th) == ("/device:TPU:0", "XLA Ops"):
        if n.startswith("mla_prologue"): layer += 1
        if ("call-start" in n or "call-done" in n or "sc_keys" in n or ("engram" in n and "gather" not in n)) and e["dur"] >= mn:
            rows.append((e["ts"] - a, e["dur"], f"TC L{layer}", n))
    elif p == "/device:TPU:0 SparseCore 0" and th == "TEC 0":
        rows.append((e["ts"] - a, e["dur"], "SC0", n))
print(f"step {(b - a) / 1000:.2f} ms")
for s, du, who, n in rows:
    print(f"{s:9.1f} {du:8.1f}  {who:7} {n[:64]}")
