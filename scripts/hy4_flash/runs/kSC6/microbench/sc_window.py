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
"""All TC ops and SparseCore ops in [a, b] us of a step (rank 0)."""
import os
KIT = os.environ.get("HY4_KIT") or os.path.abspath(
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../..")
)
import glob, sys
sys.path.insert(0, __import__('os').path.join(__import__('os').path.dirname(__import__('os').path.abspath(__file__)), '../../k55/scripts'))
from trace_load import load
run, phase, a, b = sys.argv[1], sys.argv[2], float(sys.argv[3]), float(sys.argv[4])
step = int(sys.argv[5]) if len(sys.argv) > 5 else 3
pb = sorted(glob.glob(f"{KIT}/runs/{run}/prof/{phase}/plugins/profile/*/rank0_*.xplane.pb"))[0]
ev = load(pb)["traceEvents"]
pname, tname = {}, {}
for e in ev:
    if e.get("ph") == "M" and e.get("name") == "process_name": pname[e["pid"]] = e["args"]["name"]
    if e.get("ph") == "M" and e.get("name") == "thread_name": tname[(e["pid"], e["tid"])] = e["args"]["name"]
X = [e for e in ev if e.get("ph") == "X"]
w = lambda e: (pname.get(e["pid"], ""), tname.get((e["pid"], e.get("tid")), ""))
mods = sorted([e for e in X if w(e) == ("/device:TPU:0", "XLA Modules") and "custom_kernel_custom_kernel" in e["name"]], key=lambda e: float(e["ts"]))[2:]
t0 = float(mods[step]["ts"])
rows = [e for e in X if (w(e) == ("/device:TPU:0", "XLA Ops") or ("SparseCore 0" in w(e)[0] and w(e)[1] in ("Sparse Core Ops",))) and a <= float(e["ts"]) - t0 <= b]
for e in sorted(rows, key=lambda e: float(e["ts"])):
    print(f"{'SC' if 'Sparse' in w(e)[0] else 'TC'} {e['name'][:60]:60s} {float(e['ts'])-t0:9.1f} {float(e['dur']):8.1f}")
