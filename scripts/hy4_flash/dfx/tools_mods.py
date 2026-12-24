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
"""Per-module (program) count and mean device time on TPU 0, top by total.
Usage: tools_mods.py DIR [N]"""
import collections, glob, json, sys
from xprof.convert import raw_to_tool_data as r
d = sys.argv[1]; top = int(sys.argv[2]) if len(sys.argv) > 2 else 20
pbs = sorted(glob.glob(d + "/**/*.xplane.pb", recursive=True))
pb = [p for p in pbs if "rank0" in p or "rank_0" in p] or pbs
data, _ = r.xspace_to_tool_data(pb[:1], "trace_viewer", {})
t = json.loads(data) if isinstance(data, (str, bytes)) else data
names = {}
for e in t["traceEvents"]:
    if e.get("ph") == "M" and e.get("name") in ("process_name", "thread_name"):
        names[(e.get("pid"), e.get("tid") if e["name"] == "thread_name" else None)] = e["args"]["name"]
dev = [e for e in t["traceEvents"] if e.get("ph") == "X" and names.get((e["pid"], None)) == "/device:TPU:0"]
mods = [e for e in dev if names.get((e["pid"], e.get("tid"))) == "XLA Modules"]
tot = collections.defaultdict(float); cnt = collections.defaultdict(int)
for m in mods:
    k = m["name"].split("(")[0][:70]
    tot[k] += m["dur"]; cnt[k] += 1
span = (max(m["ts"] + m["dur"] for m in mods) - min(m["ts"] for m in mods)) if mods else 0
print(f"modules {len(mods)}, busy {sum(tot.values()) / 1e3:.1f} ms of span {span / 1e3:.1f} ms")
for k, v in sorted(tot.items(), key=lambda kv: -kv[1])[:top]:
    print(f"{v / 1e3:8.1f} ms {cnt[k]:6d}x mean {v / cnt[k]:8.1f} us  {k}")
