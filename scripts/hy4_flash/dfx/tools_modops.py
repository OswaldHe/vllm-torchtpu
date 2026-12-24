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
"""Per-op mean device time in the c1 target modules (name has custom_kernel,
3-9 ms) and drafter modules (draft_tokens). Usage: tools_modops.py DIR [N]"""
import collections, glob, json, sys
from xprof.convert import raw_to_tool_data as r
d = sys.argv[1]; top = int(sys.argv[2]) if len(sys.argv) > 2 else 25
pbs = sorted(glob.glob(d + "/**/*.xplane.pb", recursive=True))
pb = [p for p in pbs if "rank0" in p] or pbs
data, _ = r.xspace_to_tool_data(pb[:1], "trace_viewer", {})
t = json.loads(data) if isinstance(data, (str, bytes)) else data
names = {}
for e in t["traceEvents"]:
    if e.get("ph") == "M" and e.get("name") in ("process_name", "thread_name"):
        names[(e.get("pid"), e.get("tid") if e["name"] == "thread_name" else None)] = e["args"]["name"]
dev = [e for e in t["traceEvents"] if e.get("ph") == "X" and names.get((e["pid"], None)) == "/device:TPU:0"]
mods = [e for e in dev if names.get((e["pid"], e.get("tid"))) == "XLA Modules"]
ops = [e for e in dev if names.get((e["pid"], e.get("tid"))) == "XLA Ops"]
for label, pred in (("target", lambda m: "custom_kernel" in m["name"] and 1000 <= m["dur"] <= 30000),
                    ("drafter", lambda m: "draft_tokens" in m["name"] or "draft_and_sample" in m["name"])):
    sel = [(m["ts"], m["ts"] + m["dur"]) for m in mods if pred(m)]
    tot = collections.defaultdict(float); cnt = collections.defaultdict(int)
    for e in ops:
        if any(a <= e["ts"] < b for a, b in sel):
            k = e["name"].split(".")[0]
            tot[k] += e["dur"]; cnt[k] += 1
    n = max(len(sel), 1)
    print(f"== {label}: {len(sel)} modules, mean {sum(b - a for a, b in sel) / n:.1f} us, ops sum {sum(tot.values()) / n:.1f} us")
    for k, v in sorted(tot.items(), key=lambda kv: -kv[1])[:top]:
        print(f"{v / n:9.1f} us {cnt[k] / n:6.1f}x  {k}")
