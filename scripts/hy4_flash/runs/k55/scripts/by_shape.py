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
import ast, collections, re, sys
sys.path.insert(0, __import__('os').path.dirname(__import__('os').path.abspath(__file__)))
from trace_load import load
ev = load(sys.argv[1])["traceEvents"]; fams = sys.argv[2].split(",")
on = lambda e, tid: e.get("ph") == "X" and str(e.get("pid")) == "3" and str(e.get("tid")) == str(tid)
fw = sorted((e for e in ev if on(e, 2) and "custom_kernel_custom_kernel" in e["name"]), key=lambda e: float(e["ts"]))[2:]
wins = [(float(m["ts"]), float(m["ts"]) + float(m["dur"])) for m in fw]
n = len(wins)
agg = collections.defaultdict(lambda: [0.0, 0])
for e in ev:
    if not on(e, 3) or e["name"].split(".")[0] not in fams: continue
    t = float(e["ts"])
    if not any(a <= t < b for a, b in wins): continue
    a = e["args"] if isinstance(e["args"], dict) else ast.literal_eval(e["args"])
    body = a["long_name"].split(" custom_call_target")[0]
    ops = re.findall(r"(\w+\[[\d,]*\])\{([^}]*)\}", body.split("custom-call(")[1])
    key = e["name"].split(".")[0] + " " + " ".join(s + ("@VMEM" if "S(1)" in l else "") for s, l in ops)
    agg[key][0] += float(e["dur"]); agg[key][1] += 1
for k, (d, c) in sorted(agg.items(), key=lambda kv: -kv[1][0]):
    print(f"{d/n:8.1f} us/step  x{c/n:5.1f}  {d/c:7.2f} us/call  {k[:200]}")
