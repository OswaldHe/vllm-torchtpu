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
"""Median device time of pure verify target modules (no 1024-token MoE) and
drafter modules, minus the start barrier. Usage: steps.py DIR..."""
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
    ev = sorted((e for e in t["traceEvents"] if e.get("ph") == "X"), key=lambda e: e["ts"])
    dev = [e for e in ev if names.get((e["pid"], None)) == "/device:TPU:0"]
    mods = [e for e in dev if names.get((e["pid"], e.get("tid"))) == "XLA Modules"]
    ops = [e for e in dev if names.get((e["pid"], e.get("tid"))) == "XLA Ops"]
    bars = [e for e in ev if e["name"] == "barrier-cores"]
    tgt, drf = [], []
    for m in mods:
        if m["dur"] < 300: continue
        a, b = m["ts"], m["ts"] + m["dur"]
        bar = sum(x["dur"] for x in bars if a - 1 <= x["ts"] < a + 5)
        if "custom_kernel" in m["name"]:
            mo = [e for e in ops if a <= e["ts"] < b]
            if any("t1024" in e["name"] for e in mo): continue
            tgt.append(m["dur"] - bar)
        elif "draft_tokens" in m["name"]:
            drf.append(m["dur"] - bar)
    print(f"{d.split('runs/')[-1]:40} target n={len(tgt)} median {np.median(tgt) if tgt else 0:8.1f} min {min(tgt) if tgt else 0:8.1f} | drafter n={len(drf)} median {np.median(drf) if drf else 0:7.1f}")
