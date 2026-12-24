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
import os
KIT = os.environ.get("HY4_KIT") or os.path.abspath(
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../..")
)
import collections, glob, sys
sys.path.insert(0, __import__('os').path.dirname(__import__('os').path.abspath(__file__)))
from trace_load import load
for ph in sys.argv[1:]:
    print("==", ph, flush=True)
    for f in sorted(glob.glob(f"{KIT}/runs/k55/prof/{ph}/plugins/profile/*/rank*_*.xplane.pb")):
        ev = load(f)["traceEvents"]
        on = lambda e, tid: e.get("ph") == "X" and str(e.get("pid")) == "3" and str(e.get("tid")) == str(tid)
        fw = sorted((e for e in ev if on(e, 2) and "custom_kernel_custom_kernel" in e["name"]), key=lambda e: float(e["ts"]))[2:]
        wins = [(float(m["ts"]), float(m["ts"]) + float(m["dur"])) for m in fw]
        agg = collections.Counter()
        for e in ev:
            if on(e, 3) and any(a <= float(e["ts"]) < b for a, b in wins):
                n = e["name"].split(".")[0]
                k = "moe" if n.startswith("dense_expert_moe") else "allreduce" if n.startswith("all_reduce") else "other"
                agg[k] += float(e["dur"])
        s = len(wins)
        print(f"  {f.split('/')[-1][:6]}: forward {sum(b-a for a,b in wins)/s:8.1f}  moe {agg['moe']/s:7.1f}  all-reduce {agg['allreduce']/s:7.1f}  other {agg['other']/s:8.1f}  us/step", flush=True)
