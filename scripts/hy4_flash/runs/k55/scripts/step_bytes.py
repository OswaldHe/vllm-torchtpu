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
"""HBM weight bytes one decode step reads per chip, from each Pallas call's operands (tokens = first dim of activations)."""
import ast, collections, re, sys
sys.path.insert(0, __import__('os').path.dirname(__import__('os').path.abspath(__file__)))
from trace_load import load
SIZE = {"bf16": 2, "f32": 4, "s32": 4, "u32": 4, "u8": 1, "s8": 1, "f8e4m3fn": 1, "pred": 1, "s64": 8}
STACKS = {41, 42, 30, 12, 4}
ev = load(sys.argv[1])["traceEvents"]; T = int(sys.argv[2])
on = lambda e, tid: e.get("ph") == "X" and str(e.get("pid")) == "3" and str(e.get("tid")) == str(tid)
fw = sorted((e for e in ev if on(e, 2) and "custom_kernel_custom_kernel" in e["name"]), key=lambda e: float(e["ts"]))
s, t = float(fw[3]["ts"]), float(fw[3]["ts"]) + float(fw[3]["dur"])
tot = collections.Counter(); per = collections.defaultdict(collections.Counter)
for e in ev:
    if not on(e, 3) or not (s <= float(e["ts"]) < t): continue
    a = e["args"] if isinstance(e["args"], dict) else ast.literal_eval(e["args"])
    ln = a.get("long_name", "")
    if a.get("hlo_category") != "custom-call" or "custom-call(" not in ln: continue
    fam = e["name"].split(".")[0]
    for dt, dims in re.findall(r"(\w+)\[([\d,]*)\]\{[^}]*\}", ln.split(" custom_call_target")[0].split("custom-call(")[1]):
        dims = [int(d) for d in dims.split(",") if d]
        n = 1
        for d in dims: n *= d
        b = n * SIZE.get(dt, 4)
        if not dims or len(dims) == 1: kind = "scalars"
        elif dims[0] == 319: kind = "cache (whole pool)"
        elif dt == "f8e4m3fn": kind = "experts (whole bank)"
        elif dims[0] == T or (len(dims) == 3 and dims[0] == T): kind = "activations"
        elif dims[0] in STACKS and len(dims) >= 2 and b < 2_000_000: kind = "stack rows"; b //= dims[0]
        elif dims[0] == 64 and len(dims) == 4: kind = "expert scales (bank)"
        else: kind = "weights"
        per[fam][kind] += b; tot[kind] += b
for f, c in sorted(per.items(), key=lambda kv: -kv[1]["weights"]):
    if c["weights"]: print(f"  {f:40s} weights {c['weights']/1e6:8.1f} MB")
print({k: round(v / 1e6, 1) for k, v in tot.items()})
