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
"""Per module (step) of a capture: duration, and TC time in SparseCore call-done
ops (waits), by kernel. Usage: scwait.py DIR..."""
import glob, json, sys, collections
import numpy as np
from xprof.convert import raw_to_tool_data as r
for d in sys.argv[1:]:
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
    ops = [e for e in ev if lane(e) == ("/device:TPU:0", "XLA Ops")]
    rows = []
    for a, b in mods:
        w = collections.Counter()
        for e in ops:
            if a <= e["ts"] < b and "call-done" in e["name"]:
                w[e["name"].split(".call-done")[0]] += e["dur"]
        rows.append(((b - a) / 1000, w))
    print(d.split("runs/")[-1], f"{len(rows)} modules, median {np.median([r[0] for r in rows]):.2f} ms")
    tot = collections.Counter()
    for _, w in rows: tot.update(w)
    for k, v in tot.most_common(6):
        print(f"   {v / len(rows):8.1f} us/module  {k}")
