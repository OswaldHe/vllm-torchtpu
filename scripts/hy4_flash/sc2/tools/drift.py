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
"""Where two runs' target steps drift apart: per layer, the time from one
gated-output all-reduce start to the next (the first from the end of the start barrier), median over the decode target
modules. Usage: drift.py DIR_A DIR_B [MODNAME]"""
import glob, json, sys
import numpy as np
from xprof.convert import raw_to_tool_data as r


def layers(d, modname):
    pbs = sorted(glob.glob(d + "/**/*.xplane.pb", recursive=True))
    pb = [p for p in pbs if "rank0" in p] or pbs
    data, _ = r.xspace_to_tool_data(pb[:1], "trace_viewer", {})
    t = json.loads(data) if isinstance(data, (str, bytes)) else data
    names = {}
    for e in t["traceEvents"]:
        if e.get("ph") == "M" and e.get("name") in ("process_name", "thread_name"):
            names[(e.get("pid"), e.get("tid") if e["name"] == "thread_name" else None)] = e["args"]["name"]
    dev = [e for e in t["traceEvents"] if e.get("ph") == "X" and names.get((e["pid"], None)) == "/device:TPU:0"]
    mods = [e for e in dev if names.get((e["pid"], e.get("tid"))) == "XLA Modules" and modname in e["name"]]
    ops = sorted((e for e in dev if names.get((e["pid"], e.get("tid"))) == "XLA Ops"), key=lambda e: e["ts"])
    bars = [e for e in t["traceEvents"] if e.get("ph") == "X" and e["name"] == "barrier-cores"]
    out = []
    for m in mods:
        a, b = m["ts"], m["ts"] + m["dur"]
        a += sum(x["dur"] for x in bars if a - 1 <= x["ts"] < a + 5)
        mo = [e for e in ops if a <= e["ts"] < b]
        if any("t1024" in e["name"] for e in mo):
            continue
        g = [e["ts"] for e in mo if e["name"].startswith("mla_gated_output")]
        if len(g) != 42:
            continue
        out.append(np.diff([a] + g + [b]))
    return np.median(np.array(out), axis=0), len(out)


mod = sys.argv[3] if len(sys.argv) > 3 else "custom_kernel"
(la, na), (lb, nb) = layers(sys.argv[1], mod), layers(sys.argv[2], mod)
print(f"modules {na} / {nb}; columns: segment ending at layer i's gated output (A, B, B-A) us")
dsa = {0, 1, 5, 9, 13, 17, 21, 25, 29, 33, 37, 41}
tot = {True: 0.0, False: 0.0}
for i, (x, y) in enumerate(zip(la, lb)):
    tag = "DSA" if i in dsa else ("end" if i == 42 else "")
    if i < 42:
        tot[i in dsa] += y - x
    print(f"{i:3d} {tag:4s} {x:8.1f} {y:8.1f} {y - x:+7.1f}")
print(f"sum DSA-ending segments {tot[True]:+.1f}, others {tot[False]:+.1f}, total {lb.sum() - la.sum():+.1f}")
