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
"""Host events inside the idle gaps of a profile: for each gap on TPU:0
longer than MIN_GAP_US, the host trace events (python / TraceMe) that
overlap it, summed by name over all such gaps.

Usage: python host_gap.py XPLANE_DIR [MIN_GAP_US] [TOP]"""
import collections
import glob
import json
import sys

from xprof.convert import raw_to_tool_data as r

path = sys.argv[1]
min_gap = float(sys.argv[2]) if len(sys.argv) > 2 else 1000
top = int(sys.argv[3]) if len(sys.argv) > 3 else 40
pb = sorted(glob.glob(path + "/**/rank0*.xplane.pb", recursive=True))[:1]
data, _ = r.xspace_to_tool_data(pb, "trace_viewer", {})
t = json.loads(data) if isinstance(data, (str, bytes)) else data
names = {}
for e in t["traceEvents"]:
    if e.get("ph") == "M" and e.get("name") in ("process_name", "thread_name"):
        key = (e.get("pid"), e.get("tid") if e["name"] == "thread_name" else None)
        names[key] = e["args"]["name"]
dev, host = [], []
for e in t["traceEvents"]:
    if e.get("ph") != "X":
        continue
    proc = names.get((e["pid"], None), "")
    thread = names.get((e["pid"], e.get("tid")), "")
    item = (e["ts"], e.get("dur", 0), e["name"], thread)
    if proc == "/device:TPU:0" and thread == "XLA Modules":
        dev.append(item)
    elif proc.startswith("/host"):
        host.append(item)
dev.sort()
gaps = []
for a, b in zip(dev, dev[1:]):
    start, end = a[0] + a[1], b[0]
    if end - start >= min_gap:
        gaps.append((start, end))
print(f"{len(gaps)} gaps >= {min_gap} us, mean {sum(e - s for s, e in gaps) / max(1, len(gaps)):.0f} us")
acc = collections.defaultdict(lambda: [0, 0.0])
for s, e in gaps:
    for ts, dur, name, thread in host:
        overlap = min(e, ts + dur) - max(s, ts)
        if overlap > 0:
            key = (thread[:20], name[:90])
            acc[key][0] += 1
            acc[key][1] += overlap
n = max(1, len(gaps))
for (thread, name), (count, total) in sorted(acc.items(), key=lambda kv: -kv[1][1])[:top]:
    print(f"{total / n:9.0f} us/gap {count / n:6.1f}x  [{thread}] {name}")
