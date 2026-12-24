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
"""Durations of the target modules over MIN_MS (prefill chunks), rank 0.
Usage: chunks.py MIN_MS DIR..."""
import glob, json, sys
import numpy as np
from xprof.convert import raw_to_tool_data as r
lo = float(sys.argv[1])
for d in sys.argv[2:]:
    pbs = sorted(glob.glob(d + "/**/*.xplane.pb", recursive=True))
    pb = [p for p in pbs if "rank0" in p] or pbs
    data, _ = r.xspace_to_tool_data(pb[:1], "trace_viewer", {})
    t = json.loads(data) if isinstance(data, (str, bytes)) else data
    names = {}
    for e in t["traceEvents"]:
        if e.get("ph") == "M" and e.get("name") in ("process_name", "thread_name"):
            names[(e.get("pid"), e.get("tid") if e["name"] == "thread_name" else None)] = e["args"]["name"]
    mods = [e["dur"] / 1e3 for e in t["traceEvents"] if e.get("ph") == "X"
            and names.get((e["pid"], None)) == "/device:TPU:0"
            and names.get((e["pid"], e.get("tid"))) == "XLA Modules"
            and "custom_kernel" in e["name"] and e["dur"] / 1e3 > lo]
    print(f"{d:45s} n={len(mods)} median {np.median(mods):.2f} ms min {min(mods):.2f} max {max(mods):.2f}")
