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
"""Per-op totals over pure verify modules (no t1024), two dirs side by side."""
import glob, json, sys, collections, os
MODE = os.environ.get("MODE", "verify")
from xprof.convert import raw_to_tool_data as r
def load(d):
    pbs = sorted(glob.glob(d + "/**/*.xplane.pb", recursive=True))
    pb = [p for p in pbs if "rank0" in p] or pbs
    data, _ = r.xspace_to_tool_data(pb[:1], "trace_viewer", {})
    t = json.loads(data) if isinstance(data, (str, bytes)) else data
    names = {}
    for e in t["traceEvents"]:
        if e.get("ph") == "M" and e.get("name") in ("process_name", "thread_name"):
            names[(e.get("pid"), e.get("tid") if e["name"] == "thread_name" else None)] = e["args"]["name"]
    ev = [e for e in t["traceEvents"] if e.get("ph") == "X" and names.get((e["pid"], None)) == "/device:TPU:0"]
    mods = [e for e in ev if names.get((e["pid"], e.get("tid"))) == "XLA Modules" and sys.argv[3] in e["name"] and e["dur"] > 300]
    ops = [e for e in ev if names.get((e["pid"], e.get("tid"))) == "XLA Ops"]
    tot = collections.Counter(); n = 0
    for m in mods:
        mo = [e for e in ops if m["ts"] <= e["ts"] < m["ts"] + m["dur"]]
        if MODE == "verify" and any("t1024" in e["name"] for e in mo): continue
        if MODE == "prefill" and not any("t1024" in e["name"] for e in mo): continue
        n += 1
        for e in mo:
            k = e["name"].split(".")[0]
            if k.startswith("conditional"): continue
            tot[k] += e["dur"]
    return {k: v / n for k, v in tot.items()}, n
a, na = load(sys.argv[1]); b, nb = load(sys.argv[2])
print(na, nb)
keys = sorted(set(a) | set(b), key=lambda k: -abs(a.get(k, 0) - b.get(k, 0)))
for k in keys[:22]:
    print(f"{a.get(k,0):9.1f} {b.get(k,0):9.1f} {b.get(k,0)-a.get(k,0):+9.1f}  {k[:60]}")
print(f"{sum(a.values()):9.1f} {sum(b.values()):9.1f}  total")
