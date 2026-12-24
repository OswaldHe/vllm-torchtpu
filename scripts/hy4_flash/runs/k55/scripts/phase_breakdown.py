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
"""Per-step device time by kernel for one rank's phase trace.

Usage: phase_breakdown.py XPLANE [--json OUT]
"""
import ast, collections, json, re, sys
sys.path.insert(0, __import__('os').path.dirname(__import__('os').path.abspath(__file__)))
from trace_load import load

def family(name):
    base = name.split(".")[0]
    if base.startswith(("fusion", "copy", "bitcast", "slice", "pad", "concatenate", "broadcast", "reshape",
                        "compare", "select", "dynamic", "gather", "scatter", "iota", "add", "convert",
                        "transpose", "custom-call", "tuple", "get-tuple", "constant", "reduce", "multiply")) \
            or base.endswith("fusion") or "_fusion" in base:
        return "XLA ops (glue)"
    if base.startswith(("async-", "slice-start", "slice-done", "copy-start", "copy-done", "all-gather", "all-reduce")):
        return "XLA " + base
    return base

def analyze(path):
    ev = load(path)["traceEvents"]
    on = lambda e, tid: e.get("ph") == "X" and str(e.get("pid")) == "3" and str(e.get("tid")) == str(tid)
    mods = sorted((e for e in ev if on(e, 2)), key=lambda e: float(e["ts"]))
    fwd = [e for e in mods if "custom_kernel_custom_kernel" in e["name"]]
    fwd = fwd[1:]  # the first step carries the profiler's start-up
    windows = [(float(e["ts"]), float(e["ts"]) + float(e["dur"])) for e in fwd]
    steps = len(windows)
    # Wall period: forward start to next forward start.
    periods = [b[0] - a[0] for a, b in zip(windows, windows[1:])]
    # Device busy per period: every module within [start_i, start_{i+1}).
    busy = []
    for (s0, _), (s1, _) in zip(windows, windows[1:]):
        busy.append(sum(float(m["dur"]) for m in mods if s0 <= float(m["ts"]) < s1))
    mod_time = collections.Counter()
    for (s0, _), (s1, _) in zip(windows, windows[1:]):
        for m in mods:
            if s0 <= float(m["ts"]) < s1:
                nm = re.sub(r"tt_jit_|_L\d+C0_*|\(\d+\)", "", m["name"])
                nm = {"pallascall___call_custom_kernel_custom_kernel": "forward",
                      "exportfx_to_mlir_traverse_and_compile_compile_mlir_as_strided": "logits",
                      "uniform_": "sampler (uniform_)", "tpu_runnersample_from_logits_argmax": "sampler (argmax)",
                      "tpu_runnersubstitute_placeholder_token_scatter": "token scatter",
                      "copy__as_strided_inverse": "input copy"}.get(nm, nm)
                mod_time[nm] += float(m["dur"])
    n_per = max(len(periods), 1)
    kern = collections.defaultdict(lambda: [0.0, 0])
    for e in ev:
        if not on(e, 3): continue
        t = float(e["ts"])
        if any(a <= t < b for a, b in windows):
            k = kern[family(e["name"])]
            k[0] += float(e["dur"]); k[1] += 1
    fwd_total = sum(b - a for a, b in windows) / steps
    return {
        "steps": steps,
        "period_us": sum(periods) / n_per if periods else None,
        "busy_us": sum(busy) / n_per if busy else None,
        "forward_us": fwd_total,
        "modules": {k: v / n_per for k, v in mod_time.most_common()},
        "kernels": {k: (v[0] / steps, v[1] / steps) for k, v in sorted(kern.items(), key=lambda kv: -kv[1][0])},
    }

if __name__ == "__main__":
    r = analyze(sys.argv[1])
    if "--json" in sys.argv:
        json.dump(r, open(sys.argv[sys.argv.index("--json") + 1], "w"), indent=1)
    print(f"steps {r['steps']}  period {r['period_us']}  busy {r['busy_us']}  forward {r['forward_us']:.1f}")
    for k, v in r["modules"].items(): print(f"  module {k:28s} {v:9.1f} us/step")
    tot = sum(v[0] for v in r["kernels"].values())
    for k, (t, n) in r["kernels"].items():
        if t > 0.5: print(f"  {t:9.1f} us/step {100*t/r['forward_us']:5.1f}%  x{n:5.1f}  {t/n:8.2f} us/call  {k}")
    print(f"  sum of ops {tot:.1f}  forward {r['forward_us']:.1f}")
