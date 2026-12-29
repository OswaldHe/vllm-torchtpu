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
"""README table (markdown) and Pareto points (CSV) from bench_sweep.sh results.

Usage: python3 sweep_tables.py TAG   (reads bench_hy4/sweep_TAG/*.json and
bench_hy4/specbench_c*_sweep_TAG.json; writes bench_hy4/pareto_TAG.csv)
One row per prompt set and concurrency: median TTFT and TPOT, interactivity
(1,000 / median TPOT, output tok/s per user), total tok/s (input and output
tokens over the run), output tok/s, and tokens a step (the acceptance length).
"""

import csv
import glob
import json
import os
import pathlib
import re
import sys

CHIPS = 8
SONNET = (1024, 8192, 16384, 32768)


def fmt(x, nd=0):
    return f"{x:,.{nd}f}"


def row(label, c, d):
    tpot = d["median_tpot_ms"]
    return (
        f"| {label} | {c} | {fmt(d['median_ttft_ms'])} "
        f"| {tpot:.2f} | {fmt(1000 / tpot)} | "
        f"{fmt(d['total_token_throughput'])} | {fmt(d['output_throughput'])} | "
        f"{d.get('spec_decode_acceptance_length') or 0:.2f} |"
    )


def main():
    tag = sys.argv[1]
    sweep = {
        os.path.basename(p)[:-5]: json.loads(pathlib.Path(p).read_text())
        for p in glob.glob(f"bench_hy4/sweep_{tag}/*.json")
    }
    out = [
        "| Prompts | Concurrency | TTFT ms | TPOT ms | Per user tok/s | Total tok/s | "
        "Output tok/s | Tokens a step |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    points = []
    for isl in SONNET:
        runs = sorted(
            (int(re.search(r"_c(\d+)$", k).group(1)), v)
            for k, v in sweep.items()
            if k.startswith(f"sonnet_isl{isl}_")
        )
        for c, d in runs:
            out.append(row(f"sonnet {isl // 1024}k / 1k", c, d))
            if d["failed"]:
                print(
                    f"warning: sonnet {isl} c{c} has {d['failed']} failed requests",
                    file=sys.stderr,
                )
            points.append(
                [
                    f"ISL {isl // 1024}k / OSL 1k tokens",
                    f"ISL {isl // 1024}k",
                    c,
                    d["median_ttft_ms"],
                    d["median_tpot_ms"],
                    1000 / d["median_tpot_ms"],
                    d["total_token_throughput"],
                    d["output_throughput"],
                    d["output_throughput"] / CHIPS,
                    d.get("spec_decode_acceptance_length") or 0,
                ]
            )
    for c in (1, 32):
        path = f"bench_hy4/specbench_c{c}_sweep_{tag}.json"
        if os.path.exists(path):
            with open(path) as f:
                out.append(row("Spec-Bench", c, json.load(f)))
    for c in (1, 8):
        d = sweep.get(f"think_math_c{c}")
        if d:
            out.append(row("math reasoning, thinking on", c, d))
    print("\n".join(out))
    with open(f"bench_hy4/pareto_{tag}.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "series",
                "label",
                "concurrency",
                "ttft_ms",
                "tpot_ms",
                "tok_s_per_user",
                "total_tok_s",
                "output_tok_s",
                "output_tok_s_per_chip",
                "tokens_per_step",
            ]
        )
        w.writerows(points)


main()
