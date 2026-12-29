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
       python3 cost_model.py REPLAY_JSON breakeven [DRAFTS] [STEP_MS]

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
"breakeven" reads one replay result and prints what a server must sustain to
cover each server cost with that run's token mix: turns per second; cached,
new and output tokens per second; rows per second, where a row is one token
position of a step (a new input token takes one row, a decode step of a
request takes DRAFTS + 1 rows, default 7 + 1); the time of a full 1,024-row
step; the requests that must decode at once to keep 1,024-row steps full;
and, with STEP_MS, the requests in flight (Little's law) when a step takes
STEP_MS. It also splits the turns into each session's first replayed turn
(cold: the replay starts a session partway, so its history is new input)
and the later turns, whose hit rate shows whether a change keeps the cache
hits: a lower hit rate bills more tokens as new input without serving any
faster.
"""

import glob
import json
import os
import re
import sys

# USD per chip-hour for TPU v6e (Trillium), read 2026-12-24 from
# https://cloud.google.com/tpu/pricing (us-east1) and, for Spot, the
# "Current Spot TPU Pricing" table of https://cloud.google.com/spot-vms/pricing
# (its us-east1 row, rechecked 2026-12-27; us-central1 has the same price).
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
        with open(path) as f:
            r = json.load(f)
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
        with open(path) as f:
            r = json.load(f)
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


def breakeven(path, drafts, step_ms):
    with open(path) as f:
        r = json.load(f)
    turns = r["completed"]
    hit = r["prefix_cache_hit_rate"] + r.get("external_hit_rate", 0)
    inp = r["total_input_tokens"] / turns
    out = r["total_output_tokens"] / turns
    acc = r["spec_decode_acceptance_length"]
    cached, new = inp * hit, inp * (1 - hit)
    decode_steps = out / acc
    rows = new + decode_steps * (drafts + 1)
    rate = turns / r["duration_s"]
    print(f"Token mix of {path} ({turns} turns in {r['duration_s']:.0f} s):\n")
    print(
        f"- A turn has {inp:,.0f} input tokens ({hit:.1%} cache hits: {cached:,.0f} "
        f"cached, {new:,.0f} new) and {out:,.0f} output tokens, at {acc:.2f} tokens a "
        f"step. It takes {rows:,.0f} rows with {drafts} draft tokens a step."
    )
    reqs = [q for q in r.get("requests", []) if q.get("status") == 200]
    if reqs and all(q.get("cached_tokens") is not None for q in reqs):
        seen, first, later = set(), [], []
        for q in sorted(reqs, key=lambda q: q["start"]):
            key = (q["lane"], q["trace"])
            (later if key in seen else first).append(q)
            seen.add(key)

        def new_of(qs):
            return sum(q["input_tokens"] - q["cached_tokens"] for q in qs)

        late_in = sum(q["input_tokens"] for q in later)
        late_hit = 1 - new_of(later) / late_in if late_in else 0.0
        print(
            f"- {len(first)} first turns (cold) carry {new_of(first):,} of the "
            f"{new_of(reqs):,} new input tokens. The {len(later)} later turns hit "
            f"{late_hit:.1%} of their input in the cache."
        )
    print(
        f"- Measured: {rate:.3f} turns/s, {rate * rows:,.0f} rows/s, "
        f"{r['concurrency']} requests in flight."
    )
    full = 1024 * decode_steps / rows
    print(
        f"- Full 1,024-row steps need {full:.1f} requests decoding at once "
        "(1,024 x decode steps a turn / rows a turn), whatever the server costs.\n"
    )
    cost = {k: v * CHIPS for k, v in CHIP_HOUR.items()}
    extra = f" | Requests in flight at {step_ms:g} ms a step" if step_ms else ""
    for name, (p_new, p_out, p_hit) in PRICES.items():
        per_turn = (cached * p_hit + new * p_new + out * p_out) / 1e6
        print(
            f"At {name} prices a turn earns ${per_turn:.6f}, "
            f"${per_turn / rows * 1e6:.3f} per million rows. A server covers its "
            "cost when 3600 x (cached x "
            f"{p_hit} + new x {p_new} + output x {p_out}) / 1e6 >= its cost per hour.\n"
        )
        print(
            "| Server price basis | Cost per hour | Turns/s | Cached tok/s | New tok/s "
            f"| Output tok/s | Rows/s | Full 1,024-row step (ms){extra} |"
        )
        print("| :--- " + "| ---: " * (7 + bool(step_ms)) + "|")
        for basis, c in cost.items():
            t = c / 3600 / per_turn
            cells = (
                f"| {basis} | ${c:.2f} | {t:.2f} | {t * cached:,.0f} | {t * new:,.0f} "
                f"| {t * out:,.0f} | {t * rows:,.0f} | {1024 / (t * rows) * 1000:.1f}"
            )
            if step_ms:
                cells += f" | {t * decode_steps * step_ms / 1000:.0f}"
            print(cells + " |")
        print()


def main():
    sweep_dir = sys.argv[1]
    if sys.argv[2] == "breakeven":
        drafts = int(sys.argv[3]) if len(sys.argv) > 3 else 7
        step_ms = float(sys.argv[4]) if len(sys.argv) > 4 else None
        breakeven(sweep_dir, drafts, step_ms)
        return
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
        "server cost: " + ", ".join(f"{k} {v:.2f}" for k, v in cost.items()) + ":\n"
    )
    print(
        "| Concurrency | Revenue, list | Revenue, lowest | "
        + " | ".join(f"Margin at list, {k}" for k in cost)
        + " | Margin at lowest, Spot |"
    )
    print("| ---: " * (4 + len(cost)) + "|")
    for r in rows:
        rl = revenue(r, PRICES["list"], mix)
        rw = revenue(r, PRICES["lowest"], mix)
        margins = " | ".join(f"{rl - c:+.2f}" for c in cost.values())
        print(
            f"| {r['conc']} | {rl:.2f} | {rw:.2f} | "
            f"{margins} | {rw - cost['Spot']:+.2f} |"
        )
    best = max(rows, key=lambda x: x["out"])
    rl = revenue(best, PRICES["list"], mix)
    print(
        f"\nAt the highest output rate (concurrency {best['conc']}), list prices "
        f"would have to rise by these factors to cover each server cost: "
        + ", ".join(f"{k} {c / rl:.2f}x" for k, c in cost.items())
    )


if __name__ == "__main__":
    main()
