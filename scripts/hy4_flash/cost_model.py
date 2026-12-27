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
"""Speed and hourly margin of a v6e-8 server, from `vllm bench serve` results.

Usage: python3 cost_model.py SWEEP_DIR ISL [chat|agentic]
       python3 cost_model.py SWEEP_DIR specbench
       python3 cost_model.py REPLAY_DIR replay

Reads SWEEP_DIR/sonnet_isl{ISL}_c*.json (bench_sweep.sh results) and prints
two Markdown tables: the speed at each concurrency, and the revenue and
margin per server-hour when the measured tokens are sold at Hy4-Flash API
prices. "chat" bills every input token as new input. "agentic" bills input
in Artificial Analysis's 7:2:1 mix of cache hits, new input and output: 7 of
every 9 input tokens at the cache-hit price. The sonnet sweeps run with
prefix caching off, so the server prefills every input token either way.
"specbench" reads SWEEP_DIR's Spec-Bench results (specbench_c*_sweep_TAG.json beside
the sweep folder, bench_sweep.sh's names) with chat billing.
"replay" reads REPLAY_DIR/c*.json (dfx/agentic_replay.py results) and bills
the input tokens the device cache or the host store served at the cache-hit
price, the rest as new input.
"""

import glob
import json
import os
import re
import sys

# USD per chip-hour for TPU v6e (Trillium), read 2026-12-24 from
# https://cloud.google.com/tpu/pricing (us-east1) and, for Spot, the
# "Current Spot TPU Pricing" table of https://cloud.google.com/spot-vms/pricing
# (the page didn't show which region that table is for).
CHIP_HOUR = {
    "Spot": 0.573957,
    "3-year": 1.22,
    "Flex-start": 1.35,
    "1-year": 1.89,
    "On demand": 2.70,
}
CHIPS = 8

# USD per million tokens (new input, output, cache hit), read 2026-12-24.
# List: Tencent Cloud's model table and OpenRouter's Tencent, DeepInfra and
# Fireworks endpoints. Lowest: OpenRouter's Fireworks Spot endpoint (Tencent
# bills Hy4 at 50 % of list until 2026-12-31, the same rates).
PRICES = {
    "list": (0.07, 0.281, 0.003),
    "lowest": (0.035, 0.1405, 0.0015),
}


def load(sweep_dir, isl):
    rows = []
    if isl == "specbench":
        folder, tag = os.path.split(os.path.normpath(sweep_dir))
        paths = glob.glob(f"{folder}/specbench_c*_{tag}.json")
    else:
        paths = glob.glob(f"{sweep_dir}/sonnet_isl{isl}_c*.json")
    for path in paths:
        conc = int(re.search(r"_c(\d+)[._]", os.path.basename(path)).group(1))
        r = json.load(open(path))
        rows.append(
            {
                "conc": conc,
                "out": r["output_throughput"],
                "inp": r["total_input_tokens"] / r["duration"],
                "ttft": r["median_ttft_ms"],
                "ttft99": r["p99_ttft_ms"],
                "user": 1000 / r["median_tpot_ms"],
                "acc": r.get("spec_decode_acceptance_length"),
                "done": r["completed"],
                "sent": r["num_prompts"],
            }
        )
    return sorted(rows, key=lambda x: x["conc"])


def load_replay(replay_dir):
    rows = []
    for path in glob.glob(f"{replay_dir}/c[0-9]*.json"):
        conc = int(re.search(r"c(\d+)\.json$", path).group(1))
        r = json.load(open(path))
        rows.append(
            {
                "conc": conc,
                "out": r["output_throughput"],
                "inp": r["total_token_throughput"] - r["output_throughput"],
                "ttft": r["median_ttft_ms"],
                "ttft99": r["p90_ttft_ms"],
                "user": 1000 / r["median_tpot_ms"],
                "acc": r.get("spec_decode_acceptance_length"),
                "done": r["completed"],
                "sent": r["completed"] + r["failed"],
                "hit": r["prefix_cache_hit_rate"] + r.get("external_hit_rate", 0),
            }
        )
    return sorted(rows, key=lambda x: x["conc"])


def revenue(row, prices, mix):
    new, out, hit = prices
    if mix == "chat":
        inp = new
    elif mix == "agentic":
        inp = (7 * hit + 2 * new) / 9
    else:
        inp = row["hit"] * hit + (1 - row["hit"]) * new
    return 3600 * (row["out"] * out + row["inp"] * inp) / 1e6


def main():
    sweep_dir = sys.argv[1]
    if sys.argv[2] == "replay":
        mix, tail = "replay", "P90"
        rows = load_replay(sweep_dir)
        print(f"Speed, Claude Code replay, from {sweep_dir}:\n")
    elif sys.argv[2] == "specbench":
        mix, tail = "chat", "P99"
        rows = load(sweep_dir, "specbench")
        print(f"Speed, Spec-Bench, from {sweep_dir}:\n")
    else:
        isl, tail = int(sys.argv[2]), "P99"
        mix = sys.argv[3] if len(sys.argv) > 3 else "chat"
        rows = load(sweep_dir, isl)
        print(f"Speed, sonnet ISL {isl}, from {sweep_dir}:\n")
    print(
        "| Concurrency | Output tok/s | Input tok/s | Median TTFT ms "
        f"| {tail} TTFT ms | Per-user tok/s | Tokens a step | Completed |"
    )
    print("| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for r in rows:
        acc = f"{r['acc']:.2f}" if r["acc"] else "-"
        print(
            f"| {r['conc']} | {r['out']:,.0f} | {r['inp']:,.0f} | {r['ttft']:,.0f} "
            f"| {r['ttft99']:,.0f} | {r['user']:,.0f} | {acc} "
            f"| {r['done']}/{r['sent']} |"
        )
    cost = {k: v * CHIPS for k, v in CHIP_HOUR.items()}
    print(
        f"\nRevenue and margin per server-hour ({mix} billing), USD; "
        "server cost: "
        + ", ".join(f"{k} {v:.2f}" for k, v in cost.items())
        + ":\n"
    )
    print(
        "| Concurrency | Revenue, list | Revenue, lowest | "
        + " | ".join(f"Margin at list, {k}" for k in cost)
        + " |"
    )
    print("| ---: " * (3 + len(cost)) + "|")
    for r in rows:
        rl = revenue(r, PRICES["list"], mix)
        rw = revenue(r, PRICES["lowest"], mix)
        margins = " | ".join(f"{rl - c:+.2f}" for c in cost.values())
        print(f"| {r['conc']} | {rl:.2f} | {rw:.2f} | {margins} |")
    best = max(rows, key=lambda x: x["out"])
    rl = revenue(best, PRICES["list"], mix)
    print(
        f"\nAt the highest output rate (concurrency {best['conc']}), list prices "
        f"would have to rise by these factors to cover each server cost: "
        + ", ".join(f"{k} {c / rl:.2f}x" for k, c in cost.items())
    )


if __name__ == "__main__":
    main()
