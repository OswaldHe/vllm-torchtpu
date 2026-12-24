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
"""Tables (markdown) and Pareto points (CSV) from bench_sweep.sh results.

Usage: python3 sweep_tables.py TAG [TAG2]   (bench_hy4/sweep_TAG/*.json; TAG2 adds its c1 rows)
Per sonnet ISL and concurrency: output tok/s (all requests), per chip (8 chips), interactivity
(1000 / median TPOT, tok/s per user), median TTFT, TPOT, ITL, and acceptance length.
"""
import csv
import glob
import json
import os
import re
import sys

CHIPS = 8


def load(tag):
    rows = {}
    for path in glob.glob(f"bench_hy4/sweep_{tag}/*.json"):
        name = os.path.basename(path)[:-5]
        rows[name] = json.load(open(path))
    return rows


def fmt(x, nd=0):
    return f"{x:,.{nd}f}"


def line(label, d):
    tpot = d["median_tpot_ms"]
    return (f"| {label} | {fmt(d['output_throughput'])} | {fmt(d['output_throughput'] / CHIPS)} | "
            f"{fmt(1000 / tpot)} | {fmt(d['median_ttft_ms'])} | {tpot:.2f} | {d['median_itl_ms']:.2f} | "
            f"{d.get('spec_decode_acceptance_length') or 0:.2f} |")


def main():
    tags = sys.argv[1:]
    data = {t: load(t) for t in tags}
    head = ("| config | output tok/s | tok/s per chip | tok/s per user | TTFT ms | TPOT ms | ITL ms | "
            "acceptance |\n| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    out, points = [], []
    for isl in (1024, 8192, 16384, 32768):
        out.append(f"\n#### Sonnet {isl // 1024}k / 1k\n\n{head}")
        for tag in tags:
            runs = sorted(((int(re.search(r"_c(\d+)$", k).group(1)), v) for k, v in data[tag].items()
                           if k.startswith(f"sonnet_isl{isl}_")), key=lambda kv: kv[0])
            for c, d in runs:
                out.append(line(f"{tag} c{c}", d))
                points.append([tag, isl, c, d["output_throughput"] / CHIPS, 1000 / d["median_tpot_ms"],
                               d["median_ttft_ms"], d["median_tpot_ms"]])
    out.append(f"\n#### Spec-Bench, 512 output tokens, no_think\n\n{head}")
    for tag in tags:
        for c in (1, 32):
            path = f"bench_hy4/specbench_c{c}_sweep_{tag}.json"
            if os.path.exists(path):
                out.append(line(f"{tag} c{c}", json.load(open(path))))
    out.append(f"\n#### Spec-Bench math reasoning, thinking on, up to 4,096 output tokens\n\n{head}")
    for tag in tags:
        for c in (1, 8):
            d = data[tag].get(f"think_math_c{c}")
            if d:
                out.append(line(f"{tag} c{c}", d))
    print("\n".join(out))
    with open(f"bench_hy4/pareto_{'_'.join(tags)}.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["tag", "isl", "concurrency", "tok_s_per_chip", "tok_s_per_user", "ttft_ms", "tpot_ms"])
        w.writerows(points)


main()
