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
"""Per-module device time on TPU:0 and the gaps between modules.
Usage: python mods.py XPLANE_DIR"""
import collections, glob, json, sys
from xprof.convert import raw_to_tool_data as r
pbs = sorted(glob.glob(sys.argv[1] + "/**/*.xplane.pb", recursive=True))
pb = [p for p in pbs if "rank0" in p] or pbs
data, _ = r.xspace_to_tool_data(pb[:1], "trace_viewer", {})
t = json.loads(data) if isinstance(data, (str, bytes)) else data
names = {}
for e in t["traceEvents"]:
    if e.get("ph") == "M" and e.get("name") in ("process_name", "thread_name"):
        names[(e.get("pid"), e.get("tid") if e["name"] == "thread_name" else None)] = e["args"]["name"]
mods = sorted((e["ts"], e.get("dur", 0), e["name"]) for e in t["traceEvents"]
              if e.get("ph") == "X" and names.get((e["pid"], None)) == "/device:TPU:0"
              and names.get((e["pid"], e.get("tid"))) == "XLA Modules")
agg = collections.defaultdict(list)
for ts, d, n in mods:
    agg[n.split("(")[0][:70]].append(d)
for n, ds in sorted(agg.items(), key=lambda kv: -sum(kv[1])):
    print(f"{sum(ds)/1e3:9.2f} ms {len(ds):4d}x {sum(ds)/len(ds):9.1f} us  {n}")
span = (mods[-1][0] + mods[-1][1] - mods[0][0]) / 1e3
busy = sum(d for _, d, _ in mods) / 1e3
print(f"span {span:.2f} ms  busy {busy:.2f} ms  idle {span - busy:.2f} ms")
if len(sys.argv) > 2:
    for ts, d, n in mods[: int(sys.argv[2])]:
        print(f"{(ts - mods[0][0])/1e3:9.3f} +{d/1e3:7.3f}  {n[:80]}")
