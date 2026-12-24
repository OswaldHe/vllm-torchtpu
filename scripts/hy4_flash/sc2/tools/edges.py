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
"""Median TC idle at the start (barrier end -> first op) and end (last op ->
module end) of decode target modules, and of drafter modules.
Usage: edges.py DIR..."""
import glob, json, sys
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
    ops = sorted((e for e in ev if lane(e) == ("/device:TPU:0", "XLA Ops")), key=lambda e: e["ts"])
    bars = [e for e in ev if e["name"] == "barrier-cores"]
    res = {"target": [], "drafter": []}
    for m in ev:
        if lane(m) != ("/device:TPU:0", "XLA Modules") or m["dur"] < 300:
            continue
        kind = "target" if "custom_kernel" in m["name"] else "drafter" if "draft_tokens" in m["name"] else None
        if kind is None:
            continue
        a, b = m["ts"], m["ts"] + m["dur"]
        mo = [e for e in ops if a <= e["ts"] < b and e["dur"] > 0.05]
        if not mo or any("t1024" in e["name"] for e in mo):
            continue
        a0 = a + sum(x["dur"] for x in bars if a - 1 <= x["ts"] < a + 5)
        res[kind].append((mo[0]["ts"] - a0, b - max(e["ts"] + e["dur"] for e in mo)))
    out = []
    for k, v in res.items():
        if v:
            v = np.array(v)
            out.append(f"{k} n={len(v)} start {np.median(v[:, 0]):5.1f} end {np.median(v[:, 1]):5.1f} us")
    print(f"{d.split('runs/')[-1]:36} " + " | ".join(out))
