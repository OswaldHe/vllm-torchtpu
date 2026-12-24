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
"""Timeline of TC module/ops and SparseCore kernels in a profile dir: per-iteration intervals."""
import glob, json, sys, collections
from xprof.convert import raw_to_tool_data as r

def events(d):
    pb = sorted(glob.glob(d + "/**/*.xplane.pb", recursive=True))[-1:]
    data, _ = r.xspace_to_tool_data(pb, "trace_viewer", {})
    t = json.loads(data) if isinstance(data, (str, bytes)) else data
    ev = t["traceEvents"]
    names = {}
    for e in ev:
        if e.get("ph") == "M" and e.get("name") in ("process_name", "thread_name"):
            names[(e.get("pid"), e.get("tid") if e["name"] == "thread_name" else None)] = e["args"]["name"]
    out = []
    for e in ev:
        if e.get("ph") != "X": continue
        out.append((names.get((e["pid"], None), ""), names.get((e["pid"], e.get("tid")), ""), e["name"], e["ts"], e.get("dur", 0)))
    return out

if __name__ == "__main__":
    ev = events(sys.argv[1])
    mods = sorted([e for e in ev if e[0] == "/device:TPU:0" and e[1] == "XLA Modules"], key=lambda e: e[3])
    sck = sorted([e for e in ev if "SparseCore" in e[0] and e[1] == "Sparse Core Modules"], key=lambda e: e[3])
    tcops = sorted([e for e in ev if e[0] == "/device:TPU:0" and e[1] == "XLA Ops"], key=lambda e: e[3])
    for m in mods[:3]:
        t0, t1 = m[3], m[3] + m[4]
        print(f"TC module {m[2][:30]} {0:8.1f} .. {t1 - t0:8.1f}")
        for s in sck:
            if s[3] < t1 + 200 and s[3] + s[4] > t0 - 200:
                print(f"   {s[0][-12:]} {s[2][:30]:30s} {s[3] - t0:8.1f} .. {s[3] + s[4] - t0:8.1f}")
        big = [o for o in tcops if t0 <= o[3] <= t1 and o[4] > 2]
        for o in big[:12]:
            print(f"      TC op {o[2][:40]:40s} {o[3] - t0:8.1f} .. {o[3] + o[4] - t0:8.1f}")


def sc_span(d):
    """Per TC module: from the first SparseCore kernel start to the last end (us), median."""
    import numpy as np
    ev = events(d)
    mods = sorted([e for e in ev if e[0] == "/device:TPU:0" and e[1] == "XLA Modules"], key=lambda e: e[3])
    sck = [e for e in ev if "SparseCore" in e[0] and e[1] == "Sparse Core Modules"]
    spans = []
    for m in mods:
        inside = [s for s in sck if m[3] <= s[3] <= m[3] + m[4]]
        if inside:
            spans.append(max(s[3] + s[4] for s in inside) - min(s[3] for s in inside))
    return float(np.median(spans)) if spans else float("nan"), float(np.median([m[4] for m in mods]))


def sc_call_breakdown(d):
    """Median per call: TC call-done wait, SC call start -> first TEC start, TEC busy span."""
    import numpy as np
    ev = events(d)
    done = sorted([e for e in ev if e[0] == "/device:TPU:0" and e[1] == "XLA Ops" and e[2].endswith("call-done")], key=lambda e: e[3])
    out = []
    for c in done:
        t0, t1 = c[3], c[3] + c[4]
        tecs = [e for e in ev if "SparseCore" in e[0] and e[1].startswith("TEC") and t0 - 1 <= e[3] <= t1]
        if not tecs: continue
        first = min(e[3] for e in tecs); last = max(e[3] + e[4] for e in tecs)
        out.append((c[4], first - t0, last - first))
    a = np.array(out)
    return tuple(np.round(np.median(a, axis=0), 1)) if len(a) else None
