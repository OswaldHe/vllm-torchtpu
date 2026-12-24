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
"""Per forward step on rank 0: SparseCore kernels (name, start offset, duration) and the TC's call-done waits."""
import os
KIT = os.environ.get("HY4_KIT") or os.path.abspath(
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../..")
)
import collections, glob, sys
sys.path.insert(0, __import__('os').path.join(__import__('os').path.dirname(__import__('os').path.abspath(__file__)), '../../k55/scripts'))
from trace_load import load

run, phase = sys.argv[1], sys.argv[2]
pb = sorted(glob.glob(f"{KIT}/runs/{run}/prof/{phase}/plugins/profile/*/rank0_*.xplane.pb"))[0]
t = load(pb)
ev = t["traceEvents"]
pname, tname = {}, {}
for e in ev:
    if e.get("ph") == "M" and e.get("name") == "process_name":
        pname[e["pid"]] = e["args"]["name"]
    if e.get("ph") == "M" and e.get("name") == "thread_name":
        tname[(e["pid"], e["tid"])] = e["args"]["name"]
X = [e for e in ev if e.get("ph") == "X"]
def where(e):
    return pname.get(e["pid"], ""), tname.get((e["pid"], e.get("tid")), "")
mods = sorted([e for e in X if where(e) == ("/device:TPU:0", "XLA Modules") and "custom_kernel_custom_kernel" in e["name"]], key=lambda e: float(e["ts"]))[2:]
print(f"{run} {phase}: {len(mods)} steps, median module {sorted(float(m['dur']) for m in mods)[len(mods)//2]:.1f} us")
sc_mod = [e for e in X if "SparseCore 0" in where(e)[0] and where(e)[1] == "Sparse Core Modules"]
sc_ops = [e for e in X if "SparseCore 0" in where(e)[0] and where(e)[1] == "Sparse Core Ops"]
tc_ops = [e for e in X if where(e) == ("/device:TPU:0", "XLA Ops")]
agg = collections.defaultdict(list)
for m in mods[:]:
    t0, t1 = float(m["ts"]), float(m["ts"]) + float(m["dur"])
    for e in sc_ops:
        ts = float(e["ts"])
        if t0 <= ts <= t1 and float(e["dur"]) > 0.5:
            agg[("SC", e["name"][:40])].append((ts - t0, float(e["dur"])))
    for e in tc_ops:
        ts = float(e["ts"])
        if t0 <= ts <= t1 and ("call-done" in e["name"] or "offload_async_done" in e["name"] or "engram" in e["name"]):
            agg[("TC", e["name"][:40])].append((ts - t0, float(e["dur"])))
n = len(mods)
for k, v in sorted(agg.items(), key=lambda kv: kv[1][0][0]):
    print(f"  {k[0]} {k[1]:40s} x{len(v)/n:4.1f}/step  first at {sorted(a for a, _ in v)[0]:8.1f}  dur/step {sum(d for _, d in v)/n:8.1f} us")
