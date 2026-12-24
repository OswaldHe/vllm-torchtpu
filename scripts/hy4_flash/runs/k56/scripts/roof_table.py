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
"""Per-kernel roofline numbers from xprof's roofline_model tool (rank 0).

Usage: roof_table.py RUN PHASE [--json OUT]
"""
import os
KIT = os.environ.get("HY4_KIT") or os.path.abspath(
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../..")
)
import collections, glob, json, re, sys
from xprof.convert import raw_to_tool_data as r

run, phase = sys.argv[1], sys.argv[2]
pb = sorted(glob.glob(f"{KIT}/runs/{run}/prof/{phase}/plugins/profile/*/rank0_*.xplane.pb"))[0]
data, _ = r.xspace_to_tool_data([pb], "roofline_model", {})
table = (json.loads(data) if isinstance(data, (str, bytes)) else data)[0]
cols = [c["id"] for c in table["cols"]]
peak_f, peak_b = float(table["p"]["peak_flop_rate"]), float(table["p"]["peak_hbm_bw"])
rows = [dict(zip(cols, [c.get("v") for c in row["c"]])) for row in table["rows"]]
rows = [x for x in rows if x["step"] == "Total"]
prog = next(x for x in rows if x["category"] == "Program")

def family(n):
    n = re.sub(r"\.\d+(\.[a-z_]+)?$", "", n)
    n = re.sub(r"\.\d+$", "", n)
    if not re.match(r"(dense|swiglu|vocab|sigmoid|hy4_flash|mla_|all_reduce)", n):
        return "XLA ops (glue)"
    return n

agg = collections.defaultdict(lambda: dict(t=0.0, n=0, f=0.0, b=0.0, bound=collections.Counter()))
for x in rows:
    if x["category"] == "Program":
        continue
    a = agg[family(x["operation"])]
    t = float(x["total_self_time"])
    a["t"] += t; a["n"] += int(x["occurrences"])
    a["f"] += float(x["measured_flop_rate"]) * t * 1e-6  # GFLOP
    a["b"] += float(x["hbm_bw"]) * t * 1e-6  # GB
    a["bound"][x["bound_by"]] += t
total = sum(a["t"] for a in agg.values())
out = {"program": {k: prog[k] for k in ("total_time", "measured_flop_rate", "hbm_bw", "operational_intensity", "bound_by", "roofline_efficiency")}, "kernels": {}}
print(f"{run} {phase}: program {prog['measured_flop_rate']/1e3:.1f} TFLOP/s ({100*prog['measured_flop_rate']/peak_f:.1f}% of peak), "
      f"HBM {prog['hbm_bw']:.0f} GB/s ({100*prog['hbm_bw']/peak_b:.0f}%), intensity {prog['operational_intensity']:.0f}, bound {prog['bound_by']}")
print(f"{'kernel':42} {'time%':>6} {'us/call':>8} {'TFLOP/s':>8} {'%peak':>6} {'GB/s':>6} {'%peak':>6} {'FLOP/B':>7}  bound")
for k, a in sorted(agg.items(), key=lambda kv: -kv[1]["t"])[:18]:
    tf = a["f"] / (a["t"] * 1e-6) / 1e3 if a["t"] else 0
    gb = a["b"] / (a["t"] * 1e-6) if a["t"] else 0
    oi = a["f"] / a["b"] if a["b"] else float("inf")
    bound = a["bound"].most_common(1)[0][0]
    out["kernels"][k] = dict(share=a["t"] / total, us_per_call=a["t"] / a["n"], tflops=tf, gbps=gb, intensity=oi, bound=bound)
    print(f"{k[:42]:42} {100*a['t']/total:6.1f} {a['t']/a['n']:8.1f} {tf:8.1f} {100*tf*1e3/peak_f:6.1f} {gb:6.0f} {100*gb/peak_b:6.0f} {oi:7.1f}  {bound}")
if "--json" in sys.argv:
    json.dump(out, open(sys.argv[sys.argv.index("--json") + 1], "w"), indent=1)
