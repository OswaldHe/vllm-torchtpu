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
"""Pareto plot (tok/s per chip against tok/s per user) from sweep_tables.py's CSV.

Usage: .plotvenv/bin/python plot_pareto.py bench_hy4/pareto_TAG.csv OUT.png
"""
import csv
import sys
from collections import defaultdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

rows = list(csv.DictReader(open(sys.argv[1])))
series = defaultdict(list)
for r in rows:
    series[(r["tag"], int(r["isl"]))].append(
        (float(r["tok_s_per_user"]), float(r["tok_s_per_chip"]), int(r["concurrency"])))
colors = {1024: "#1565c0", 8192: "#2e7d32", 16384: "#e65100", 32768: "#6a1b9a"}
fig, ax = plt.subplots(figsize=(7.5, 5))
for (tag, isl), pts in sorted(series.items()):
    pts.sort()
    xs, ys, cs = zip(*pts)
    style = "-o" if len(pts) > 1 else "*"
    ax.plot(xs, ys, style, color=colors[isl], label=f"{isl // 1024}k / 1k" + (f" ({tag})" if len(pts) == 1 else ""),
            markersize=5 if len(pts) > 1 else 11)
    for x, y, c in pts:
        if len(pts) > 1:
            ax.annotate(f"c{c}", (x, y), textcoords="offset points", xytext=(4, 3), fontsize=7, color=colors[isl])
ax.set_xlabel("Interactivity: output tok/s per user (1000 / median TPOT)")
ax.set_ylabel("Throughput: output tok/s per chip")
ax.set_title("Hy4-Flash-FP8 on TPU v6e-8, DFly K7 + adaptive skip + retrained correction, sonnet, greedy")
ax.title.set_fontsize(9)
ax.grid(True, linewidth=0.3)
ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig(sys.argv[2], dpi=150)
print("wrote", sys.argv[2])
