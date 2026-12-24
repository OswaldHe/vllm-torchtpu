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
ev = load(sys.argv[1])["traceEvents"]
on = lambda e, tid: e.get("ph") == "X" and str(e.get("pid")) == "3" and str(e.get("tid")) == str(tid)
fw = sorted((e for e in ev if on(e, 2) and "custom_kernel_custom_kernel" in e["name"]), key=lambda e: float(e["ts"]))
a, b = float(fw[2]["ts"]), float(fw[-1]["ts"])
n = len(fw) - 3
stat = collections.defaultdict(list)
for e in ev:
    if e.get("ph") == "X" and str(e.get("pid")) != "3" and a <= float(e["ts"]) < b:
        nm = e["name"]
        if nm in ("MapDmaBuffer", "H2D Dispatch", "XlaLinearize", "D2H Dispatch", "tpu::System::AllocateAndFillTupleIndexTable") or nm.startswith(("$engram.py", "$hooks.py:162", "PjRtCApiCompiler::BufferFromHostBuffer", "Pregraph bytecode", "$tpu_runner.py:3786 _prepare_inputs", "$utils.py:306")):
            stat[nm[:60]].append(float(e["dur"]))
print(f"{n} steady steps")
for k, v in sorted(stat.items(), key=lambda kv: -sum(kv[1])):
    v.sort()
    print(f"  {k:60s} n/step {len(v)/n:5.1f}  median {v[len(v)//2]:8.1f}  max {v[-1]:8.1f}  sum/step {sum(v)/n:8.1f}")
