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
"""Side-by-side table of Pareto probes (probe_drive.sh), run from the kit folder.

Usage: python3 dfx/probe_table.py BASE_TAG [TAG ...]
Per probe: output tok/s, tok/s per user (1,000 / median TPOT) and median TTFT
of each sonnet point; median TTFT, tok/s per user, total and output tok/s of
the agentic points; the smoke test's verdict; and how many greedy outputs at
concurrency 1 (four standard tasks) and agentic check outputs equal BASE's.
"""
import json
import os
import sys

TASKS = ("code5", "summ5", "trans5", "reason5")
SONNET = (("1k c1", 1024, 1), ("1k c8", 1024, 8), ("1k c64", 1024, 64),
          ("8k c1", 8192, 1), ("8k c32", 8192, 32))


def load(path):
    return json.load(open(path)) if os.path.exists(path) else None


def outputs(tag):
    out = {}
    for task in TASKS:
        path = f"dfx/out/{tag}c1_{task}.jsonl"
        if os.path.exists(path):
            for line in open(path):
                r = json.loads(line)
                out[r["id"]] = [t for _, ids in r["chunks"] for t in ids]
    return out


def point(d, ttft_key="median_ttft_ms"):
    if not d:
        return "-"
    return (f"{d['output_throughput']:,.0f} / {1000 / d['median_tpot_ms']:,.0f} / "
            f"{d[ttft_key]:,.0f}")


def agentic(d):
    if not d:
        return "-"
    return (f"{d['median_ttft_ms']:,.0f} / {1000 / d['median_tpot_ms']:,.0f} / "
            f"{d['total_token_throughput']:,.0f} / {d['output_throughput']:,.0f}")


def main():
    tags = sys.argv[1:]
    base_out = outputs(tags[0])
    base_check = load(f"bench_hy4/agentic_{tags[0]}/check.json")
    head = (["Probe"] + [f"sonnet {n} (out tok/s / per user / TTFT ms)" for n, _, _ in SONNET]
            + ["agentic c1 (TTFT ms / per user / total / out)", "agentic c4", "smoke",
               "c1 outputs = base", "agentic outputs = base", "agentic batched x4 = base"])
    print("| " + " | ".join(head) + " |")
    print("| :--- |" + " ---: |" * (len(head) - 1))
    for tag in tags:
        cells = [tag]
        for _, isl, c in SONNET:
            cells.append(point(load(f"bench_hy4/sweep_{tag}/sonnet_isl{isl}_c{c}.json")))
        for c in (1, 4):
            cells.append(agentic(load(f"bench_hy4/agentic_{tag}/c{c}.json")))
        smoke = f"dfx/runs/PR_{tag}/smoke.log"
        cells.append("-" if not os.path.exists(smoke) else
                     ("FAIL" if "[FAIL]" in open(smoke).read() else "pass"))
        mine = outputs(tag)
        same = sum(1 for k, v in mine.items() if base_out.get(k) == v)
        cells.append(f"{same} of {len(mine)}")
        check = load(f"bench_hy4/agentic_{tag}/check.json")
        if check and base_check:
            pairs = list(zip(base_check["requests"], check["requests"]))
            cells.append(f"{sum(a['token_ids'] == b['token_ids'] for a, b in pairs)} of {len(pairs)}")
        else:
            cells.append("-")
        x4 = load(f"bench_hy4/agentic_{tag}/check_x4.json")
        if x4 and base_check:
            pairs = list(zip(base_check["requests"], x4["requests"]))
            cells.append(f"{sum(a['token_ids'] == b['token_ids'] for a, b in pairs)} of {len(pairs)}")
        else:
            cells.append("-")
        print("| " + " | ".join(cells) + " |")


main()
