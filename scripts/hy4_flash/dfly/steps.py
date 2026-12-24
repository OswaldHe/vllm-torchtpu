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
"""Device timeline of one profile capture on TPU:0: each XLA module's
duration and the idle gap before it, summed by module name.

Usage: python steps.py XPLANE_DIR_OR_FILE [N_SEQUENCE_LINES]"""
import collections
import glob
import json
import os
import sys

from xprof.convert import raw_to_tool_data as r


def modules(path):
    pbs = [path] if path.endswith(".pb") else sorted(
        glob.glob(path + "/**/*.xplane.pb", recursive=True))
    pb = [p for p in pbs if "rank0" in p or len(pbs) == 1] or pbs
    data, _ = r.xspace_to_tool_data(pb[:1], "trace_viewer", {})
    t = json.loads(data) if isinstance(data, (str, bytes)) else data
    names = {}
    for e in t["traceEvents"]:
        if e.get("ph") == "M" and e.get("name") in ("process_name", "thread_name"):
            key = (e.get("pid"), e.get("tid") if e["name"] == "thread_name" else None)
            names[key] = e["args"]["name"]
    out = []
    for e in t["traceEvents"]:
        if e.get("ph") != "X":
            continue
        if names.get((e["pid"], None)) == "/device:TPU:0" and names.get(
                (e["pid"], e.get("tid"))) == "XLA Modules":
            out.append((e["ts"], e.get("dur", 0), e["name"]))
    return pb[0], sorted(out)


def main():
    pb, mods = modules(sys.argv[1])
    show = int(sys.argv[2]) if len(sys.argv) > 2 else 40
    print(pb)
    total = collections.defaultdict(lambda: [0, 0.0, 0.0])  # count, busy, gap before
    prev_end = None
    for i, (ts, dur, name) in enumerate(mods):
        gap = 0.0 if prev_end is None else max(0.0, ts - prev_end)
        key = name.split("(")[0][:60]
        total[key][0] += 1
        total[key][1] += dur
        total[key][2] += gap
        if i < show:
            print(f"{gap:9.1f} gap  {dur:9.1f} us  {name[:90]}")
        prev_end = ts + dur
    span = mods[-1][0] + mods[-1][1] - mods[0][0]
    busy = sum(d for _, d, _ in mods)
    print(f"\nspan {span / 1e3:.2f} ms, busy {busy / 1e3:.2f} ms ({busy / span:.0%}), "
          f"{len(mods)} modules")
    print(f"{'count':>6} {'busy ms':>9} {'mean us':>9} {'gap-before ms':>13}  module")
    for key, (n, b, g) in sorted(total.items(), key=lambda kv: -kv[1][1])[:25]:
        print(f"{n:6d} {b / 1e3:9.2f} {b / n:9.1f} {g / 1e3:13.2f}  {key}")


main()
