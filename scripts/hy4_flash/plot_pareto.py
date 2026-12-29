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
"""Two Pareto plots from a points CSV (sweep_tables.py writes one): total
tok/s and output tok/s against interactivity (output tok/s per user), one line
per `series` column value (at most four), in the CSV's order.

Usage: PLOTVENV/bin/python plot_pareto.py POINTS.csv OUT_PREFIX "TITLE"
       [LEGEND_LOC [END_NOTE]]
(LEGEND_LOC: a matplotlib legend location, default "upper right". END_NOTE: a
sentence that replaces the labels at the high-concurrency end of the lines,
for plots where those ends lie close together.) Writes OUT_PREFIX_total.png
and OUT_PREFIX_output.png. A filled marker is on its series' Pareto front (no
other concurrency of that series is at least as fast on both axes); a hollow
one isn't.
"""

import csv
import os
import sys
from collections import defaultdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# Categorical slots 1 to 4 of the dataviz default palette, light mode; each
# series also has its own marker and a direct label.
STYLE = (("#257de0", "o"), ("#f47230", "s"), ("#00b894", "^"), ("#f2a600", "D"))
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"


def place(ax, fig, labels, points):
    """Draw (x, y, text, color) labels right of their points, nudged up past other
    labels and the markers at (x, y) in points."""
    fig.canvas.draw()
    to_px = ax.transData.transform
    m = 5 * fig.dpi / 72
    box = ax.get_window_extent()
    boxes = [(px - m, py - m, 2 * m, 2 * m) for px, py in (to_px(p) for p in points)]
    for x, y, text, color in sorted(labels, key=lambda t: to_px((t[0], t[1]))[1]):
        px, py = to_px((x, y))
        w, h = 4.6 * len(text) * fig.dpi / 72, 10 * fig.dpi / 72
        lx, ly = px + 6 * fig.dpi / 72, py - h / 2
        own = (px - m, py - m, 2 * m, 2 * m)

        def clear(y, h=h, lx=lx, w=w, own=own):
            return box.y0 <= y <= box.y1 - h and not any(
                lx < bx + bw and bx < lx + w and y < by + bh and by < y + h
                for bx, by, bw, bh in boxes
                if (bx, by, bw, bh) != own
            )

        ly = (
            next(
                (
                    ly + d
                    for k in range(400)
                    for d in ((k // 2 + 1) * 2 * (1 if k % 2 else -1),)
                    if clear(ly + d)
                ),
                ly,
            )
            if not clear(ly)
            else ly
        )
        boxes.append((lx, ly, w, h))
        ax.annotate(
            text,
            (x, y),
            xytext=((lx - px) * 72 / fig.dpi, (ly - py) * 72 / fig.dpi),
            textcoords="offset points",
            fontsize=7.5,
            color=color,
            va="bottom",
            arrowprops=dict(arrowstyle="-", color=GRID, linewidth=0.6)
            if abs(ly + h / 2 - py) > h
            else None,
        )


def front(pts):
    return [
        not any(q[0] >= p[0] and q[1] >= p[1] and q[:2] != p[:2] for q in pts)
        for p in pts
    ]


def plot(series, ykey, ylabel, title, path, legend_loc, end_note=None):
    fig, ax = plt.subplots(figsize=(8, 5.2))
    labels, points = [], []
    for (name, rows), (color, marker) in zip(series.items(), STYLE):
        pts = sorted(
            ((r["tok_s_per_user"], r[ykey], int(r["concurrency"])) for r in rows),
            key=lambda p: p[2],
        )
        xs, ys, cs = zip(*pts)
        ax.plot(xs, ys, "-", color=color, linewidth=2, zorder=2)
        for (x, y, c), on in zip(pts, front(pts)):
            ax.plot(
                x,
                y,
                marker,
                markersize=8,
                color=color,
                markeredgecolor=color,
                markerfacecolor=color if on else "white",
                markeredgewidth=1.6,
                zorder=3,
            )
        ax.plot(
            [], [], "-" + marker, color=color, linewidth=2, markersize=8, label=name
        )
        points += list(zip(xs, ys))
        labels.append((xs[0], ys[0], f"{rows[0]['label']}, concurrency {cs[0]}", INK))
        if not end_note:
            labels.append(
                (xs[-1], ys[-1], f"{rows[0]['label']}, concurrency {cs[-1]}", INK2)
            )
    ax.set_yscale("log")
    lo, hi = (
        min(r[ykey] for rows in series.values() for r in rows),
        max(r[ykey] for rows in series.values() for r in rows),
    )
    ax.set_ylim(lo / 1.25, hi * 1.25)
    ticks = [
        t
        for t in (100, 200, 500, 1000, 2000, 5000, 10000, 20000, 50000, 100000)
        if lo / 1.25 <= t <= hi * 1.25
    ]
    ax.yaxis.set_major_locator(matplotlib.ticker.FixedLocator(ticks))
    ax.yaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    ax.yaxis.set_major_formatter(matplotlib.ticker.StrMethodFormatter("{x:,.0f}"))
    ax.set_xlim(
        0, max(r["tok_s_per_user"] for rows in series.values() for r in rows) * 1.3
    )
    ax.set_xlabel(
        "Interactivity (output tok/s per user = 1,000 / median TPOT in ms)", color=INK
    )
    ax.set_ylabel(ylabel, color=INK)
    ax.set_title(title, fontsize=9, color=INK, loc="left")
    ax.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(INK2)
    ax.tick_params(colors=INK2, labelsize=8)
    ax.legend(fontsize=8, frameon=False, loc=legend_loc)
    if end_note:
        ax.text(
            0.02,
            0.03,
            end_note,
            transform=ax.transAxes,
            fontsize=7.5,
            color=INK2,
            va="bottom",
        )
    fig.tight_layout()
    place(ax, fig, labels, points)
    fig.savefig(path, dpi=150)
    print("wrote", path)


def main():
    csv_path, prefix, title = sys.argv[1], sys.argv[2], sys.argv[3]
    legend_loc = sys.argv[4] if len(sys.argv) > 4 else "upper right"
    end_note = sys.argv[5] if len(sys.argv) > 5 else None
    series = defaultdict(list)
    with open(csv_path) as f:
        for r in csv.DictReader(f):
            series[r["series"]].append(
                dict(
                    {k: float(v) for k, v in r.items() if k not in ("series", "label")},
                    label=r["label"],
                )
            )
    assert len(series) <= len(STYLE), "at most four series"
    os.makedirs(os.path.dirname(prefix) or ".", exist_ok=True)
    plot(
        series,
        "total_tok_s",
        "Total throughput, input + output (tok/s, 8-chip server, log scale)",
        title,
        f"{prefix}_total.png",
        legend_loc,
        end_note,
    )
    plot(
        series,
        "output_tok_s",
        "Output throughput (tok/s, 8-chip server, log scale)",
        title,
        f"{prefix}_output.png",
        legend_loc,
        end_note,
    )


main()
