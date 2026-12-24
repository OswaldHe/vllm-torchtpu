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
"""In-model TC/SC overlap of the IndexPool select: per prefill forward, the
TC ops between select_sc call-start and call-done, and the SC TEC busy span.
Usage: inmodel.py PROFILE_DIR"""
import os
KIT = os.environ.get("HY4_KIT") or os.path.abspath(
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "../..")
)
import collections, glob, sys
sys.path.insert(0, f"{KIT}/sc2/micro")
import timeline
d = sys.argv[1]
pb = sorted(glob.glob(d + "/**/rank0*.xplane.pb", recursive=True))
ev = timeline.events(pb[0].rsplit("/", 1)[0])
tc = [e for e in ev if e[0] == "/device:TPU:0" and e[1] == "XLA Ops"]
mods = [e for e in ev if e[0] == "/device:TPU:0" and e[1] == "XLA Modules" and e[4] > 5000]
sc = [e for e in ev if "SparseCore" in e[0] and e[1].startswith("TEC") and "select_sc" in e[2]]
print(len(mods), "forward modules >5 ms;", len(sc), "SC TEC events")
for m in sorted(mods, key=lambda e: e[3])[:6]:
    a, b = m[3], m[3] + m[4]
    starts = sorted(e for e in tc if a <= e[3] < b and "select_sc.call-start" in e[2])
    dones = sorted(e for e in tc if a <= e[3] < b and "select_sc.call-done" in e[2])
    tecs = sorted(e for e in sc if a <= e[3] < b)
    by = collections.defaultdict(list)
    for e in tecs:
        by[round(e[3], -1)].append(e)
    busy = [max(x[4] for x in v) for v in by.values()]
    tc_ops = collections.defaultdict(float)
    for s, dn in zip(starts, dones):
        for e in tc:
            if s[3] < e[3] < dn[3] and "call-" not in e[2]:
                tc_ops[e[2].split(".")[0]] += e[4]
    wait = sum(dn[4] for dn in dones)
    print(f"module {m[4]/1e3:.1f} ms: {len(starts)} SC selects, SC busy {sum(busy):.0f} us "
          f"(mean {sum(busy)/max(len(busy),1):.0f}), TC call-done wait {wait:.0f} us; TC work during SC:",
          ", ".join(f"{k} {v:.0f}" for k, v in sorted(tc_ops.items(), key=lambda kv: -kv[1])[:5]))
