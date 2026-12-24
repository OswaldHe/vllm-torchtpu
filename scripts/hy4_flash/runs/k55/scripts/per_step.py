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
import sys
sys.path.insert(0, __import__('os').path.dirname(__import__('os').path.abspath(__file__)))
from trace_load import load
ev = load(sys.argv[1])["traceEvents"]
on = lambda e, tid: e.get("ph") == "X" and str(e.get("pid")) == "3" and str(e.get("tid")) == str(tid)
mods = sorted((e for e in ev if on(e, 2)), key=lambda e: float(e["ts"]))
ops = sorted((float(e["ts"]), float(e["dur"])) for e in ev if on(e, 3))
fw = [m for m in mods if "custom_kernel_custom_kernel" in m["name"]]
prev_end = None
import bisect
starts = [o[0] for o in ops]
for i, m in enumerate(fw):
    s, d = float(m["ts"]), float(m["dur"])
    j = bisect.bisect_left(starts, s)
    first = ops[j][0] - s
    busy = sum(min(o[0] + o[1], s + d) - o[0] for o in ops[j:bisect.bisect_left(starts, s + d)])
    # device idle between the previous forward's end and this one's first op
    idle = None if prev_end is None else ops[j][0] - prev_end
    print(f"step {i}: forward {d:8.1f} us, first op at +{first:7.1f}, op busy {busy:8.1f}, gap since prev forward end {idle if idle is None else round(idle,1)}")
    prev_end = s + d
