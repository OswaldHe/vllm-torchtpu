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
"""SparseCore ops in the drafter programs: each drafter run's span, the SC
token-memory op's span within it, and the TensorCore's busy time while it
runs. Usage: tools_sc.py DIR"""
import glob, json, statistics, sys
from xprof.convert import raw_to_tool_data as r
d = sys.argv[1]
pbs = sorted(glob.glob(d + "/**/*.xplane.pb", recursive=True))
pb = [p for p in pbs if "rank0" in p or "rank_0" in p] or pbs
data, _ = r.xspace_to_tool_data(pb[:1], "trace_viewer", {})
t = json.loads(data) if isinstance(data, (str, bytes)) else data
pn, tn = {}, {}
for e in t["traceEvents"]:
    if e.get("ph") == "M" and e.get("name") == "process_name":
        pn[e["pid"]] = e["args"]["name"]
    if e.get("ph") == "M" and e.get("name") == "thread_name":
        tn[(e["pid"], e["tid"])] = e["args"]["name"]
X = [e for e in t["traceEvents"] if e.get("ph") == "X"]
lines = {}
for e in X:
    lines.setdefault((pn.get(e["pid"]), tn.get((e["pid"], e.get("tid")))), []).append(e)
for k, v in sorted(lines.items(), key=lambda kv: str(kv[0])):
    if "TPU:0" in str(k[0]) or "SparseCore" in str(k[0]):
        names = {}
        for e in v:
            names[e["name"][:60]] = names.get(e["name"][:60], 0) + 1
        top = sorted(names.items(), key=lambda kv: -kv[1])[:4]
        print(k, len(v), top)
sc = [e for e in X if "token_memory" in e["name"]]
print("token_memory events", len(sc), "durs median", statistics.median(e["dur"] for e in sc) if sc else None)
for e in sc[:5]:
    print(pn.get(e["pid"]), tn.get((e["pid"], e.get("tid"))), e["name"][:80], e["ts"], e["dur"])
tec = [e for e in X if e["name"].startswith("hy4_flash_token_memory_sc.") and tn.get((e["pid"], e.get("tid"))) == "TEC 0"]
drf = [e for e in X if "draft_and_sample" in e["name"] and tn.get((e["pid"], e.get("tid"))) == "XLA Modules" and pn.get(e["pid"]) == "/device:TPU:0"]
scm = [e for e in X if tn.get((e["pid"], e.get("tid"))) == "Sparse Core Modules"]
print("SC kernel (TEC) us:", [round(e["dur"], 1) for e in tec])
print("SC module us:", [round(e["dur"], 1) for e in scm])
print("drafter module us:", [round(e["dur"], 1) for e in drf])
starts = [e["ts"] for e in X if e["name"] == "hy4_flash_token_memory_sc.call-start"]
dones = [e for e in X if e["name"] == "hy4_flash_token_memory_sc.call-done"]
for s, dn, m, k in zip(starts, dones, drf, tec):
    print(f"drafter {m['ts']:.0f}+{m['dur']:.0f}: SC start at +{s - m['ts']:.0f}, kernel {k['ts'] - m['ts']:.0f}..{k['ts'] + k['dur'] - m['ts']:.0f}, done at +{dn['ts'] - m['ts']:.0f} ({dn['dur']:.1f} us)")
