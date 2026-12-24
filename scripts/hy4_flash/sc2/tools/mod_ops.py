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
"""Per-op device time inside the target forward modules whose duration lies in
[lo_ms, hi_ms]; op names without numeric suffix. Usage: fwd_ops.py DIR LO HI"""
import collections, glob, json, sys
from xprof.convert import raw_to_tool_data as r
d, lo, hi, MODNAME = sys.argv[1], float(sys.argv[2]), float(sys.argv[3]), sys.argv[4]
pbs = sorted(glob.glob(d + "/**/*.xplane.pb", recursive=True))
pb = [p for p in pbs if "rank0" in p] or pbs
data, _ = r.xspace_to_tool_data(pb[:1], "trace_viewer", {})
t = json.loads(data) if isinstance(data, (str, bytes)) else data
names = {}
for e in t["traceEvents"]:
    if e.get("ph") == "M" and e.get("name") in ("process_name", "thread_name"):
        names[(e.get("pid"), e.get("tid") if e["name"] == "thread_name" else None)] = e["args"]["name"]
dev = [e for e in t["traceEvents"] if e.get("ph") == "X" and names.get((e["pid"], None)) == "/device:TPU:0"]
mods = [(e["ts"], e["ts"] + e["dur"]) for e in dev if names.get((e["pid"], e.get("tid"))) == "XLA Modules"
        and MODNAME in e["name"] and lo * 1e3 <= e["dur"] <= hi * 1e3]
ops = [e for e in dev if names.get((e["pid"], e.get("tid"))) == "XLA Ops"]
tot = collections.defaultdict(float)
cnt = collections.defaultdict(int)
for e in ops:
    if any(a <= e["ts"] < b for a, b in mods):
        k = e["name"].split(".")[0]
        tot[k] += e["dur"]; cnt[k] += 1
n = max(len(mods), 1)
print(f"{n} modules, mean {sum(b - a for a, b in mods) / n / 1e3:.3f} ms")
for k, v in sorted(tot.items(), key=lambda kv: -kv[1])[:int(sys.argv[5]) if len(sys.argv) > 5 else 22]:
    print(f"{v / n:9.1f} us {cnt[k] / n:6.1f}x  {k}")
