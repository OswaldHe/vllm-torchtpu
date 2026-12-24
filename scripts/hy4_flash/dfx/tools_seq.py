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
"""Programs on TPU 0 in time order (name, start offset, duration), from the
first target program. Usage: tools_seq.py DIR [N]"""
import glob, json, sys
from xprof.convert import raw_to_tool_data as r
d = sys.argv[1]; n = int(sys.argv[2]) if len(sys.argv) > 2 else 40
pbs = sorted(glob.glob(d + "/**/*.xplane.pb", recursive=True))
pb = [p for p in pbs if "rank_0" in p or "rank0" in p] or pbs
data, _ = r.xspace_to_tool_data(pb[:1], "trace_viewer", {})
t = json.loads(data) if isinstance(data, (str, bytes)) else data
names = {}
for e in t["traceEvents"]:
    if e.get("ph") == "M" and e.get("name") in ("process_name", "thread_name"):
        names[(e.get("pid"), e.get("tid") if e["name"] == "thread_name" else None)] = e["args"]["name"]
mods = sorted((e for e in t["traceEvents"] if e.get("ph") == "X" and names.get((e["pid"], None)) == "/device:TPU:0"
        and names.get((e["pid"], e.get("tid"))) == "XLA Modules"), key=lambda e: e["ts"])
t0 = mods[0]["ts"]; prev = t0
for m in mods[:n]:
    print(f"{(m['ts'] - t0) / 1e3:9.3f} ms gap {(m['ts'] - prev) / 1e3:7.3f} dur {m['dur']:8.1f} us  {m['name'][:60]}")
    prev = m["ts"] + m["dur"]
