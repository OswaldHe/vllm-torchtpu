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
import collections, sys
sys.path.insert(0, __import__('os').path.dirname(__import__('os').path.abspath(__file__)))
from trace_load import load
from phase_breakdown import family
ev = load(sys.argv[1])["traceEvents"]
on = lambda e, tid: e.get("ph") == "X" and str(e.get("pid")) == "3" and str(e.get("tid")) == str(tid)
mods = sorted((e for e in ev if on(e, 2) and "custom_kernel_custom_kernel" in e["name"]), key=lambda e: float(e["ts"]))[1:]
ops = sorted((e for e in ev if on(e, 3)), key=lambda e: float(e["ts"]))
gap_by = collections.defaultdict(lambda: [0.0, 0]); prev_by = collections.defaultdict(float)
for m in mods:
    s, t = float(m["ts"]), float(m["ts"]) + float(m["dur"])
    inside = [o for o in ops if s <= float(o["ts"]) < t]
    end = s
    prev = "program start"
    for o in inside:
        g = float(o["ts"]) - end
        if g > 0.5:
            k = gap_by[family(o["name"])]; k[0] += g; k[1] += 1
            prev_by[prev] += g
        end = max(end, float(o["ts"]) + float(o["dur"]))
        prev = family(o["name"])
    if t - end > 0.5:
        gap_by["(program end)"][0] += t - end
n = len(mods)
print("gaps before op (us/step, count/step):")
for k, (g, c) in sorted(gap_by.items(), key=lambda kv: -kv[1][0])[:10]:
    print(f"  {g/n:8.1f}  x{c/n:6.1f}  {k}")
print("gaps after op:")
for k, g in sorted(prev_by.items(), key=lambda kv: -kv[1])[:6]:
    print(f"  {g/n:8.1f}  {k}")
async_ = collections.Counter()
for e in ev:
    if on(e, 4): async_[e["name"].split(".")[0]] += float(e["dur"])
print("async line:", [(k, round(v / n, 1)) for k, v in async_.most_common(6)])
