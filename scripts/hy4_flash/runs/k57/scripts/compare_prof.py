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
"""Rank 0's steady-state forward time and per-kernel device time per step,
BASE vs NEW (argv 1, 2), for each captured phase.

Usage: compare_prof.py BASE NEW PHASE [PHASE ...]   (e.g. c64_1k/decode_only)
"""
import os
KIT = os.environ.get("HY4_KIT") or os.path.abspath(
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../..")
)

import collections
import glob
import statistics
import sys

sys.path.insert(0, __import__('os').path.join(__import__('os').path.dirname(__import__('os').path.abspath(__file__)), '../../k55/scripts'))
from phase_breakdown import family  # noqa: E402
from trace_load import load  # noqa: E402

ROOT = f"{KIT}/runs"


def rank0(run, phase):
    paths = glob.glob(f"{ROOT}/{run}/prof/{phase}/plugins/profile/*/rank0_*.xplane.pb")
    if not paths:  # an unphased capture: the whole session
        whole = phase.split("/")[0]
        paths = glob.glob(f"{ROOT}/{run}/prof/{whole}/plugins/profile/*/rank0_*.xplane.pb")
    return sorted(paths)[0] if paths else None


def stats(path):
    ev = load(path)["traceEvents"]

    def on(e, tid):
        return e.get("ph") == "X" and str(e.get("pid")) == "3" and str(e.get("tid")) == str(tid)

    mods = sorted((e for e in ev if on(e, 2)), key=lambda e: float(e["ts"]))
    fwd = [e for e in mods if "custom_kernel_custom_kernel" in e["name"]][2:]
    windows = [(float(e["ts"]), float(e["ts"]) + float(e["dur"])) for e in fwd]
    kern = collections.defaultdict(float)
    for e in ev:
        if on(e, 3):
            t = float(e["ts"])
            if any(a <= t < b for a, b in windows):
                kern[family(e["name"])] += float(e["dur"])
    n = len(windows)
    gaps = [b[0] - a[1] for a, b in zip(windows, windows[1:])]
    return {
        "gap_med": statistics.median(gaps) if gaps else 0,
        "steps": n,
        "forward_med": statistics.median(b - a for a, b in windows) if n else 0,
        "kernels": {k: v / n for k, v in kern.items()} if n else {},
    }


BASE, NEW = sys.argv[1], sys.argv[2]
for phase in sys.argv[3:]:
    a, b = rank0(BASE, phase), rank0(NEW, phase)
    if not a or not b:
        print(phase, "missing", a, b)
        continue
    x, y = stats(a), stats(b)
    print(f"== {phase}: steps {x['steps']} / {y['steps']}; forward median "
          f"{x['forward_med']:.0f} -> {y['forward_med']:.0f} us "
          f"({100 * (y['forward_med'] / x['forward_med'] - 1):+.1f}%); idle gap "
          f"between forwards median {x['gap_med']:.0f} -> {y['gap_med']:.0f} us")
    keys = sorted(set(x["kernels"]) | set(y["kernels"]), key=lambda k: -x["kernels"].get(k, 0))
    for k in keys[:int(__import__("os").environ.get("TOP", "16"))]:
        u, v = x["kernels"].get(k, 0), y["kernels"].get(k, 0)
        d = f"{100 * (v / u - 1):+.1f}%" if u else "new"
        print(f"   {k[:44]:44} {u:9.1f} -> {v:9.1f} us/step  {d}")
