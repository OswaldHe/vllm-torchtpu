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
"""Median device time of the target (custom_kernel, >= 1 ms) and drafter
programs, and the time per step. Usage: tools_med.py DIR..."""
import glob, json, statistics, sys
from xprof.convert import raw_to_tool_data as r
for d in sys.argv[1:]:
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
    tgt = [m for m in mods if "custom_kernel" in m["name"] and m["dur"] >= 1000]
    drf = [m for m in mods if "draft" in m["name"]]
    starts = [m["ts"] for m in tgt]
    steps = [b - a for a, b in zip(starts, starts[1:])]
    small = [m["dur"] for m in mods if "export_L589" in m["name"]]
    print(f"{d}: target n={len(tgt)} median {statistics.median(m['dur'] for m in tgt):.0f} us, "
          f"drafter median {statistics.median(m['dur'] for m in drf) if drf else 0:.0f} us, "
          f"step median {statistics.median(steps) if steps else 0:.0f} us, helper sum/step {sum(small) / max(len(tgt), 1):.0f} us")
