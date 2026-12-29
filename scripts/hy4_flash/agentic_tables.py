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
"""README table (markdown) and Pareto points (CSV) from dfx/agentic_replay.py
sweeps: prefix caching off, on, and on with the host KV offload.

Usage: python3 agentic_tables.py OFF_TAG ON_TAG [OFFLOAD_TAG]   (reads
bench_hy4/agentic_TAG/cN.json; writes bench_hy4/pareto_agentic.csv)
One row per setting and concurrency: requests finished, their mean input
tokens, median TTFT and TPOT, interactivity (1,000 / median TPOT), total
tok/s (input and output tokens over the run), output tok/s, the shares of
input tokens served from the device prefix cache and from host memory, and
tokens a step (the acceptance length).
"""

import csv
import glob
import json
import pathlib
import re
import sys

CHIPS = 8


def fmt(x, nd=0):
    return f"{x:,.{nd}f}"


def main():
    out = [
        "| Prefix caching | Concurrency | Requests "
        "| Mean input tokens | TTFT ms | TPOT ms | "
        "Per user tok/s | Total tok/s | Output tok/s | Device cache hits | Host hits | "
        "Tokens a step |",
        (
            "| :--- | ---: | ---: | ---: | ---: | ---: | "
            "---: | ---: | ---: | ---: | ---: | ---: |"
        ),
    ]
    points = []
    names = ("off", "on", "on, host offload")
    for tag, name in zip(sys.argv[1:4], names):
        paths = glob.glob(f"bench_hy4/agentic_{tag}/c[0-9]*.json")
        runs = sorted((int(re.search(r"c(\d+)\.json$", p).group(1)), p) for p in paths)
        runs = [(c, json.loads(pathlib.Path(p).read_text())) for c, p in runs]
        for c, d in runs:
            if d["failed"]:
                print(
                    f"warning: caching {name} c{c} has {d['failed']} failed requests",
                    file=sys.stderr,
                )
            tpot = d["median_tpot_ms"]
            out.append(
                f"| {name} | {c} | {d['completed']} | {fmt(d['mean_input_tokens'])} | "
                f"{fmt(d['median_ttft_ms'])} | {tpot:.2f} | {fmt(1000 / tpot)} | "
                f"{fmt(d['total_token_throughput'])} | {fmt(d['output_throughput'])} | "
                f"{100 * d['prefix_cache_hit_rate']:.1f} % | "
                f"{100 * d.get('external_hit_rate', 0):.1f} % | "
                f"{d['spec_decode_acceptance_length'] or 0:.2f} |"
            )
            label = "host offload" if "offload" in name else f"caching {name}"
            points.append(
                [
                    f"Claude Code sessions, caching {name}",
                    label,
                    c,
                    d["median_ttft_ms"],
                    tpot,
                    1000 / tpot,
                    d["total_token_throughput"],
                    d["output_throughput"],
                    d["output_throughput"] / CHIPS,
                    d["spec_decode_acceptance_length"] or 0,
                ]
            )
    print("\n".join(out))
    with open("bench_hy4/pareto_agentic.csv", "w", newline="") as f:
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
