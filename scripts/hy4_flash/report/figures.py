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
"""Draws the charts of docs/reports/hy4_flash_tpu_v6e.md from measured.json
(collect.py) and curated.json.

Usage: PLOTVENV/bin/python figures.py OUT_DIR [NAME ...]
Writes OUT_DIR/NAME.png for every chart, or only the named ones. animations.py
draws the GIFs.
"""

import datetime
import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
with open(os.path.join(HERE, "measured.json")) as f:
    M = json.load(f)
with open(os.path.join(HERE, "curated.json")) as f:
    C = json.load(f)
# Categorical slots of the dataviz default palette (light mode), in order.
BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN, VIOLET, RED = (
    "#257de0",
    "#f47230",
    "#00b894",
    "#f2a600",
    "#ee7fac",
    "#008a17",
    "#6a4ce2",
    "#ec4647",
)
INK, INK2, GRID, GRAY = "#191919", "#666666", "#e6e6e6", "#b3b3b3"
FAMILY_COLOR = {
    "MoE experts": BLUE,
    "Collectives": ORANGE,
    "Window attention": AQUA,
    "Sparse attention and IndexPool": YELLOW,
    "Attention projections": MAGENTA,
    "iHC mix": GREEN,
    "Router and dense MLPs": VIOLET,
    "Other": GRAY,
}
FAMILY_KEYS = [
    ("MoE experts", ("dense_expert_moe",)),
    (
        "Collectives",
        (
            "all_reduce",
            "ring_scatter",
            "ring_gather",
            "distributed_all_gather",
            "take_ring_rows",
            "all-gather",
            "matmul_all_reduce",
        ),
    ),
    (
        "Window attention",
        ("hy4_flash_mla-swa", "hy4_flash_mla_decode-swa", "hy4_flash_mla_fused-swa"),
    ),
    (
        "Sparse attention and IndexPool",
        (
            "hy4_flash_mla-dsa",
            "hy4_flash_mla_decode-dsa",
            "hy4_flash_mla_fused-dsa",
            "hy4_flash_dsa_compact",
            "hy4_flash_indexpool",
            "hy4_flash_indexer",
        ),
    ),
    (
        "Attention projections",
        ("mla_prologue", "mla_gated_output", "mla_tensorcore_kv_write"),
    ),
    ("iHC mix", ("hy4_flash_hc",)),
    ("Router and dense MLPs", ("sigmoid_topk_router", "dense_matmul", "swiglu_mlp")),
]


def family(name):
    for fam, keys in FAMILY_KEYS:
        if name.startswith(keys):
            return fam
    return "Other"


def style(ax, grid="both"):
    ax.grid(True, axis=grid, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(INK2)
    ax.tick_params(colors=INK2, labelsize=8)


def save(fig, out, name):
    path = os.path.join(out, name + ".png")
    fig.savefig(path, dpi=150, facecolor="white")
    plt.close(fig)
    print("wrote", path)


def when(stamp):
    return datetime.datetime.strptime(stamp, "%Y%m%d-%H%M%S")


FINAL = "Final configuration with the DFly drafter, Dec 26"


def pareto_1k(out):
    """Output tok/s against tok/s per user at 1k / 1k: how the front moved."""
    fig, ax = plt.subplots(figsize=(8, 5))
    marks = ((GRAY, "v"), (ORANGE, "s"), (AQUA, "^"), (VIOLET, "D"), (BLUE, "o"))
    for (name, rows), (color, marker) in zip(M["pareto_1k"].items(), marks):
        xs = [r["per_user_tok_s"] for r in rows]
        ys = [r["output_tok_s"] for r in rows]
        ax.plot(
            xs,
            ys,
            "-" + marker,
            color=color,
            linewidth=2,
            markersize=7,
            label=name,
            markeredgecolor="white",
            markeredgewidth=0.8,
        )
        if name == FINAL:
            continue  # the final line's markers get full labels below
        ax.annotate(
            f"concurrency {rows[0]['concurrency']}",
            (xs[0], ys[0]),
            xytext=(7, -3),
            textcoords="offset points",
            fontsize=7.5,
            color=INK2,
        )
        ax.annotate(
            f"concurrency {rows[-1]['concurrency']}",
            (xs[-1], ys[-1]),
            xytext=(-8, 2),
            textcoords="offset points",
            fontsize=7.5,
            color=INK2,
            ha="right",
        )
    final = {r["concurrency"]: r for r in M["pareto_1k"][FINAL]}
    # The points the report's summary and profit section cite.
    for c, dx, dy, ha in (
        (1, -2, -34, "right"),
        (8, 9, 2, "left"),
        (32, 9, 2, "left"),
        (64, 9, -3, "left"),
        (256, 9, 6, "left"),
    ):
        r = final[c]
        ax.annotate(
            f"concurrency {c}: {r['output_tok_s']:,.0f} output tok/s, "
            f"{r['per_user_tok_s']:.0f} tok/s per user",
            (r["per_user_tok_s"], r["output_tok_s"]),
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=7.5,
            color=INK,
            ha=ha,
        )
    ax.set_yscale("log")
    ax.yaxis.set_major_locator(
        matplotlib.ticker.FixedLocator([50, 100, 200, 500, 1000, 2000, 5000, 10000])
    )
    ax.yaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    ax.yaxis.set_major_formatter(matplotlib.ticker.StrMethodFormatter("{x:,.0f}"))
    ax.set_ylim(50, 14000)
    ax.set_xlim(
        -95,
        1.09
        * max(r["per_user_tok_s"] for rows in M["pareto_1k"].values() for r in rows),
    )
    ax.set_xticks(range(0, 901, 100))
    ax.set_xlabel(
        "Interactivity (output tok/s per user = 1,000 / median TPOT in ms)", color=INK
    )
    ax.set_ylabel("Output throughput (tok/s, 8-chip server, log scale)", color=INK)
    ax.set_title(
        "Workload: 1,024 input tokens and 1,024 output tokens per request.\n"
        "Each marker is one concurrency (requests in flight).",
        fontsize=9,
        color=INK,
        loc="left",
    )
    style(ax)
    ax.legend(fontsize=8, frameon=False, loc="lower right")
    fig.tight_layout()
    save(fig, out, "pareto_1k_builds")


STEP_NAMES = {
    "basefix": "Baseline build",
    "k20full": "Pallas attention,\nIndexPool, iHC",
    "k37": "MoE and routing\nkernels",
    "k54": "Every block on Pallas,\nPallas all-reduces",
    "k57": "Engram hash on device,\nrows by host DMA",
    "k61": "Expert placement,\nfused all-reduces",
    "kSC6": "Engram reads on\nSparseCores",
    "kDF5full": "DFly drafter,\n5 draft tokens per step",
    "SW7": "7 draft tokens per step,\nskipping, retrained correction",
    "AK": "Greedy tokens from shards,\ntwo-stage verify",
    "SPON2": "Split iHC streams",
    "P128S": "Sweep of Dec 24",
    "RR2": "Routing before\nthe all-gather",
    "KW": "One attention call\nper layer",
    "FR2": "Gated output with\nits reduce-scatter",
    "EG": "IndexPool and\nEngram kernels",
    "LR3": "Co-activation placement,\nlatent MoE rows",
    "RPT": "Final sweep",
}


def trajectory(out):
    """Output tok/s of one request and of 64 requests after each step, in time order."""
    kinds = {
        "plain": (BLUE, "o", "No speculative decoding (random prompts)"),
        "dfly-random": (
            ORANGE,
            "s",
            "DFly drafter, first build (random prompts, temperature 0.9)",
        ),
        "dfly-sonnet": (AQUA, "^", "DFly drafter (sonnet prompts, greedy)"),
    }
    steps = [t for t in M["timeline"] if t["tag"] in STEP_NAMES]
    fig, axes = plt.subplots(3, 1, figsize=(12, 9.4), sharex=True)
    panels = (
        (
            axes[0],
            "c1",
            "Concurrency 1 (workload: 1,024 input tokens, 1,024 output tokens)",
        ),
        (axes[1], "c64", "Concurrency 64"),
        (axes[2], "c96", "Concurrency 96 (measured from Dec 24)"),
    )
    for ax, key, title in panels:
        for kind, (color, marker, label) in kinds.items():
            pts = [
                (i, t[key]["output_tok_s"])
                for i, t in enumerate(steps)
                if t["kind"] == kind and t.get(key)
            ]
            ax.plot(
                [p[0] for p in pts],
                [p[1] for p in pts],
                "-" + marker,
                color=color,
                linewidth=2,
                markersize=8,
                label=label,
                markeredgecolor="white",
                markeredgewidth=0.8,
            )
            for x, y in pts:
                ax.annotate(
                    f"{y:,.0f}",
                    (x, y),
                    xytext=(0, 8),
                    textcoords="offset points",
                    fontsize=8,
                    color=INK,
                    ha="center",
                )
        ax.set_ylabel("Output throughput (tok/s)", color=INK)
        ax.set_title(title, fontsize=9.5, color=INK, loc="left")
        ax.set_ylim(0, max(t[key]["output_tok_s"] for t in steps if t.get(key)) * 1.18)
        ax.yaxis.set_major_formatter(matplotlib.ticker.StrMethodFormatter("{x:,.0f}"))
        style(ax, grid="y")
    axes[0].legend(fontsize=8, frameon=False, loc="upper left")
    axes[2].set_xticks(range(len(steps)))
    labels = []
    for t in steps:
        d = when("20261218-120400" if t["tag"] == "basefix" else t["date"])
        labels.append(f"{d:%b %d}\n{STEP_NAMES[t['tag']]}")
    axes[2].set_xticklabels(
        labels,
        fontsize=7,
        color=INK,
        rotation=38,
        ha="right",
        rotation_mode="anchor",
        linespacing=1.05,
    )
    axes[2].set_xlim(-0.5, len(steps) - 0.5)
    fig.tight_layout()
    save(fig, out, "trajectory")


def acceptance(out):
    """Acceptance by draft position, the checkpoint's DFly against the final
    configuration."""
    tasks = C["acceptance_by_position"]["tasks"]
    names = {
        "Python code": "Python code instructions",
        "JSON (json-mode-eval)": "json-mode-eval",
        "Creative writing": "Creative writing",
    }
    fig, axes = plt.subplots(1, len(tasks), figsize=(12.5, 3.2), sharey=True)
    for ax, (name, t) in zip(axes, tasks.items()):
        ax.plot(
            range(1, 6),
            [100 * v for v in t["start"]],
            "-s",
            color=ORANGE,
            linewidth=2,
            markersize=5,
            label="Checkpoint DFly, 5 draft tokens per step",
        )
        ax.plot(
            range(1, 8),
            [100 * v for v in t["final"]],
            "-o",
            color=BLUE,
            linewidth=2,
            markersize=5,
            label="Final drafter, 7 draft tokens per step",
        )
        ax.set_title(names.get(name, name), fontsize=8.5, color=INK, loc="left")
        ax.set_xticks(range(1, 8))
        ax.set_ylim(0, 100)
        style(ax)
    axes[0].set_ylabel("Steps that accept the draft token (%)", color=INK, fontsize=8)
    axes[2].set_xlabel(
        "Position of the draft token in the step (1 = first draft token)",
        color=INK,
        fontsize=8.5,
    )
    axes[0].legend(fontsize=7, frameon=False, loc="lower left")
    fig.tight_layout()
    save(fig, out, "acceptance_by_position")


def tasks(out):
    """Median TPOT at concurrency 1 per task, start and final."""
    rows = sorted(C["tasks_c1"]["rows"], key=lambda r: r[4])
    fig, ax = plt.subplots(figsize=(8, 3.6))
    for i, (name, a0, a1, t0, t1, change) in enumerate(rows):
        ax.plot([t0, t1], [i, i], "-", color=GRAY, linewidth=2, zorder=1)
        ax.plot(
            t0,
            i,
            "s",
            color=ORANGE,
            markersize=8,
            zorder=2,
            label="Checkpoint DFly (5 draft tokens per step)" if i == 0 else None,
        )
        ax.plot(
            t1,
            i,
            "o",
            color=BLUE,
            markersize=8,
            zorder=2,
            label="Final drafter (7 draft tokens per step)" if i == 0 else None,
        )
        ax.annotate(
            f"{1000 / t1:,.0f} tok/s per user ({change:+.1f} "
            f"% TPOT paired, {a1:.2f} tokens per step)",
            (max(t0, t1), i),
            xytext=(8, -3),
            textcoords="offset points",
            fontsize=7.5,
            color=INK,
        )
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([r[0] for r in rows], fontsize=8, color=INK)
    ax.set_xlim(0.9, 6.6)
    ax.set_xlabel("Median TPOT at concurrency 1 (ms, lower is faster)", color=INK)
    style(ax, grid="x")
    ax.legend(
        fontsize=8, frameon=False, loc="lower left", bbox_to_anchor=(0.0, 1.0), ncol=2
    )
    fig.tight_layout()
    save(fig, out, "tasks_tpot_c1")


def sc_ablation(out):
    """Latency change of each SparseCore switch by context length and concurrency."""
    a = C["sparsecore_ablation"]
    names, cols = list(a["rows"]), a["columns"]
    fig, ax = plt.subplots(figsize=(10.6, 3.0))
    cmap = matplotlib.colors.LinearSegmentedColormap.from_list(
        "div", [BLUE, "#f2f2f2", RED]
    )
    data = [a["rows"][n] for n in names]
    ax.imshow(data, cmap=cmap, vmin=-12, vmax=12, aspect="auto")
    for i, row in enumerate(data):
        for j, v in enumerate(row):
            ax.text(
                j,
                i,
                f"{v:+.1f}",
                ha="center",
                va="center",
                fontsize=8.5,
                color="white" if abs(v) > 6 else INK,
                fontweight="bold" if v <= -3 else "normal",
            )
    ax.set_xticks(range(len(cols)))
    ax.set_xticklabels(cols, fontsize=7, color=INK)
    ax.set_yticks(range(len(names)))
    ax.set_yticklabels(
        [
            "KV compaction",
            "Second compaction run\n(TensorCore attends while\nSparseCores copy)",
            "SparseCore share of\nthe IndexPool selection",
        ],
        fontsize=8,
        color=INK,
    )
    ax.set_xticks([x - 0.5 for x in range(1, len(cols))], minor=True)
    ax.set_yticks([y - 0.5 for y in range(1, len(names))], minor=True)
    ax.grid(which="minor", color="white", linewidth=2)
    ax.tick_params(which="both", length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_title(
        "Change of the median inter-token latency when "
        "the setting is on, in % (negative is faster)",
        fontsize=9,
        color=INK,
        loc="left",
    )
    ax.set_xlabel(
        "Input length (tokens) and concurrency (requests in flight)",
        color=INK,
        fontsize=8.5,
    )
    fig.tight_layout()
    save(fig, out, "sparsecore_ablation")


def engram_wait(out):
    """TensorCore time spent on Engram reads per prefill chunk, by variant."""
    rows = C["engram_ablation"]["rows"]
    fig, ax = plt.subplots(figsize=(8, 2.7))
    for i, (name, forward, wait) in enumerate(rows):
        ax.barh(i, wait, height=0.56, color=BLUE)
        ax.text(
            wait + 14,
            i,
            f"{wait:,.0f} µs" if wait >= 1 else f"{wait} µs",
            va="center",
            fontsize=8,
            color=INK,
        )
        ax.text(
            1790,
            i,
            f"forward pass {forward / 1000:.2f} ms",
            va="center",
            ha="right",
            fontsize=8,
            color=INK2,
        )
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([r[0] for r in rows], fontsize=8, color=INK)
    ax.invert_yaxis()
    ax.set_xlim(0, 1800)
    ax.set_xticks(range(0, 1201, 200))
    ax.set_xlabel(
        "TensorCore time on Engram reads in one 1,024-token prefill chunk, µs",
        color=INK,
        fontsize=8.5,
    )
    style(ax, grid="x")
    fig.tight_layout()
    save(fig, out, "engram_wait")


def step_breakdown(out):
    """Device time of a 1,024-token step at concurrency 96 by kernel family, four
    builds."""
    profiles = M["profiles"]
    fig, ax = plt.subplots(figsize=(9.6, 3.8))
    fams = list(FAMILY_COLOR)
    for i, (name, p) in enumerate(profiles.items()):
        left = 0.0
        vals = dict(p["families_ms"])
        vals["Other"] = vals.get("Other", 0) + vals.pop("Idle", 0)
        for f in fams:
            v = vals[f]
            ax.add_patch(
                Rectangle(
                    (left + 0.04, i - 0.3),
                    max(v - 0.08, 0.01),
                    0.6,
                    color=FAMILY_COLOR[f],
                )
            )
            if v >= 1.6:
                ax.text(
                    left + v / 2,
                    i,
                    f"{v:.1f}",
                    ha="center",
                    va="center",
                    fontsize=8,
                    color="white"
                    if f in ("MoE experts", "Router and dense MLPs", "iHC mix")
                    else INK,
                )
            left += v
        ax.text(
            left + 0.3,
            i,
            f"{p['median_ms']:.1f} ms",
            va="center",
            fontsize=8.5,
            color=INK,
            fontweight="bold",
        )
    ax.set_yticks(range(len(profiles)))
    ax.set_yticklabels(
        [n.replace("c96, ", "").replace(" (", "\n(") for n in profiles],
        fontsize=8,
        color=INK,
    )
    ax.invert_yaxis()
    ax.set_xlim(0, 42)
    ax.set_ylim(len(profiles) - 0.5, -0.5)
    ax.set_xlabel(
        "Device time of one target forward pass on one chip "
        "(ms), for a 1,024-token step at concurrency 96",
        color=INK,
        fontsize=8.5,
    )
    style(ax, grid="x")
    handles = [Rectangle((0, 0), 1, 1, color=FAMILY_COLOR[f]) for f in fams]
    ax.legend(
        handles,
        fams,
        fontsize=7.5,
        frameon=False,
        ncol=4,
        loc="upper center",
        bbox_to_anchor=(0.46, 1.26),
    )
    fig.tight_layout()
    save(fig, out, "step_breakdown_c96")


SHORT = (
    ("all_reduce_ring", "ring all-reduce"),
    ("ring_gather", "all-gather"),
    ("ring_scatter", "reduce-scatter"),
    ("mla_prologue", "prologue"),
    ("hy4_flash_indexpool_update", "IndexPool update"),
    ("hy4_flash_mla-dsa-bq8", "sparse attention,\nverify windows"),
    ("hy4_flash_mla-dsa-bq128", "sparse, prefill rows"),
    ("hy4_flash_mla_fused-dsa", "sparse, decode and\nprefill rows"),
    ("swiglu_mlp", "dense MLP\n(layer 0)"),
    ("vocab_embedding", "embedding"),
    ("mla_gated_output_ring_scatter", "gated output and\nreduce-scatter"),
    ("mla_gated_output", "gated output"),
    ("dense_expert_moe", "MoE experts\n(layer 1)"),
    ("hy4_flash_hc", "iHC mix"),
    ("reshape", "copies"),
)


def trace(out):
    """One forward at concurrency 96 as the device ran it: the whole run by kernel
    family, then the first 1.5 ms with the SparseCore tracks."""
    t = M["trace_c96"]
    fig, (top, ax) = plt.subplots(2, 1, figsize=(11, 5.6), height_ratios=(1, 4.2))
    for start, dur, fam in t["strip"]:
        top.add_patch(
            Rectangle(
                (start / 1000, 0), dur / 1000, 1, color=FAMILY_COLOR[fam], linewidth=0
            )
        )
    top.add_patch(
        Rectangle(
            (0, -0.12),
            1.5,
            1.24,
            fill=False,
            edgecolor=INK,
            linewidth=1.2,
            clip_on=False,
        )
    )
    top.set_xlim(0, t["forward_ms"])
    top.set_ylim(0, 1)
    top.set_yticks([])
    top.set_title(
        f"One target forward pass on one chip, {t['forward_ms']:.1f} "
        "ms: 42 layers, a 1,024-token step at "
        "concurrency 96 (the box is the part below)",
        fontsize=9,
        color=INK,
        loc="left",
    )
    top.set_xlabel("ms", color=INK2, fontsize=8, labelpad=1)
    for s in ("top", "right", "left"):
        top.spines[s].set_visible(False)
    top.tick_params(colors=INK2, labelsize=8)
    tc_y, dma_y, vec_y = 3.0, 1.15, 0.0
    below = 0
    for start, dur, name in t["tensorcore"]:
        if name.endswith(".call-done"):
            if dur > 20:
                ax.add_patch(
                    Rectangle(
                        (start, tc_y - 0.36),
                        dur,
                        0.72,
                        facecolor="white",
                        edgecolor=INK2,
                        hatch="////",
                        linewidth=0.8,
                    )
                )
                ax.text(
                    start + dur / 2,
                    tc_y + 0.46,
                    f"waits {dur:.0f} µs for\nthe Engram rows",
                    ha="center",
                    va="bottom",
                    fontsize=7.5,
                    color=INK,
                )
            continue
        if "call-" in name:
            continue
        ax.add_patch(
            Rectangle(
                (start, tc_y - 0.36),
                dur,
                0.72,
                color=FAMILY_COLOR[family(name)],
                linewidth=0,
            )
        )
        label = next((s for k, s in SHORT if name.startswith(k)), None)
        if not label or dur < 12:
            continue
        dur = min(dur, 1500 - start)  # label the part inside the window
        if dur >= 8.2 * max(len(line) for line in label.split("\n")):
            ax.text(
                start + dur / 2,
                tc_y,
                label,
                ha="center",
                va="center",
                fontsize=6.8,
                color=INK,
                linespacing=0.95,
            )
        else:
            y = tc_y - 0.62 - 0.24 * (below % 4)
            below += 1
            ax.plot(
                [start + dur / 2] * 2, [tc_y - 0.38, y + 0.1], color=INK2, linewidth=0.5
            )
            ax.text(
                start + dur / 2,
                y,
                label.replace("\n", " "),
                ha="center",
                va="center",
                fontsize=6.6,
                color=INK,
            )
    for core, track, start, dur, name in t["sparsecore"]:
        if dur <= 0:
            continue
        if track == "TEC 0":
            ax.add_patch(
                Rectangle(
                    (start, vec_y - 0.3 + (0.32 if core.endswith("1") else 0)),
                    max(dur, 6),
                    0.28,
                    color=YELLOW,
                    linewidth=0,
                )
            )
        elif name.startswith("hy4_flash_engram"):
            ax.add_patch(
                Rectangle(
                    (start + 1, dma_y - 0.3), dur - 2, 0.6, color=GRAY, linewidth=0
                )
            )
            ax.text(
                start + dur / 2,
                dma_y,
                f"Engram rows, one\nhead: {dur:.0f} µs",
                ha="center",
                va="center",
                fontsize=7.2,
                color=INK,
                linespacing=0.95,
            )
    tec = sorted(s[2] for s in t["sparsecore"] if s[1] == "TEC 0")
    ax.annotate(
        "IndexPool selection of 10/16 of the row\nblocks: 9 µs on each SparseCore",
        (tec[0] + 5, 0.36),
        xytext=(tec[0] + 40, 0.52),
        fontsize=7.5,
        color=INK,
        arrowprops=dict(arrowstyle="-", color=INK2, linewidth=0.6),
    )
    ax.set_yticks([tc_y, dma_y, vec_y])
    ax.set_yticklabels(
        [
            "TensorCore",
            "SparseCore\nscalar subcores\n(DMA from host)",
            "SparseCores\nvector subcores",
        ],
        fontsize=8,
        color=INK,
    )
    ax.set_ylim(-0.5, 4.3)
    ax.set_xlim(0, 1500)
    ax.set_xlabel(
        "µs from the start of the forward pass: embedding, "
        "layer 0, the first Engram layer, layer 1",
        color=INK,
        fontsize=8.5,
    )
    style(ax, grid="x")
    handles = [Rectangle((0, 0), 1, 1, color=c) for c in FAMILY_COLOR.values()]
    fig.legend(
        handles,
        list(FAMILY_COLOR),
        fontsize=7.5,
        frameon=False,
        ncol=8,
        loc="lower center",
        bbox_to_anchor=(0.5, -0.005),
        columnspacing=1.2,
        handlelength=1.2,
    )
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    save(fig, out, "device_trace_c96")


def profit(out):
    """Revenue per server-hour against the server's cost at each price basis."""
    fig, ax = plt.subplots(figsize=(8.4, 4.8))
    rows = M["profit"]
    xs = range(len(rows))
    ax.plot(
        xs,
        [r["revenue_list"] for r in rows],
        "-o",
        color=BLUE,
        linewidth=2,
        markersize=7,
        label=(
            "Revenue with DFly at the list price (\\$0.07 "
            "input, \\$0.281 output per million tokens)"
        ),
    )
    ax.plot(
        xs,
        [r["revenue_lowest"] for r in rows],
        "-^",
        color=AQUA,
        linewidth=2,
        markersize=7,
        label=(
            "Revenue with DFly at the lowest OpenRouter price "
            "(\\$0.035 input, \\$0.1405 output per million tokens)"
        ),
    )
    ns = {r["concurrency"]: r for r in M["profit_no_speculation"]}
    ax.plot(
        [i for i, r in enumerate(rows) if r["concurrency"] in ns],
        [ns[r["concurrency"]]["revenue_list"] for r in rows if r["concurrency"] in ns],
        "-s",
        color=ORANGE,
        linewidth=2,
        markersize=6,
        label="Revenue without speculative decoding at the list price",
    )
    for name, cost in M["server_hour"].items():
        ax.axhline(cost, color=INK2, linewidth=0.9, linestyle=(0, (4, 3)))
        ax.text(
            len(rows) - 0.42,
            cost + 0.18,
            f"{name}: \\${cost:.2f}",
            fontsize=7.5,
            color=INK,
            ha="left",
        )
    for i, r in enumerate(rows):
        ax.annotate(
            f"{r['per_user_tok_s']:.0f}",
            (i, r["revenue_list"]),
            xytext=(0, 8),
            textcoords="offset points",
            fontsize=7,
            color=INK2,
            ha="center",
        )
    ax.set_title(
        "Dashed lines: server cost in USD per hour. Numbers "
        "on the blue line: interactivity in tok/s per user.",
        fontsize=9,
        color=INK,
        loc="left",
    )
    ax.set_xticks(list(xs))
    ax.set_xticklabels([str(r["concurrency"]) for r in rows])
    ax.set_xlim(-0.4, len(rows) + 1.7)
    ax.set_ylim(0, 23)
    ax.set_xlabel(
        "Concurrency (requests in flight); workload: "
        "1,024 input and 1,024 output tokens, greedy",
        color=INK,
    )
    ax.set_ylabel("USD per server-hour (8 chips)", color=INK)
    style(ax, grid="y")
    ax.legend(fontsize=7.5, frameon=False, loc="upper left", bbox_to_anchor=(0.0, 0.93))
    fig.tight_layout()
    save(fig, out, "profit")


def agent_profit(out):
    """Agent sessions at concurrency 64: revenue per server-hour by token class against
    the Spot server's cost, and the revenue over the replay."""
    A = M["agent_sessions"]
    runs, cost = A["runs"], A["spot_cost"]
    lo, hi = A["window_s"]
    classes = (
        ("output", "Output tokens", BLUE, 0.281),
        ("new", "New input tokens", ORANGE, 0.07),
        ("cached", "Cached input tokens", AQUA, 0.003),
    )
    mean = {k: sum(r["revenue"][k] for r in runs) / len(runs) for k, *_ in classes}
    total = sum(mean.values())
    fig, (ax, bx) = plt.subplots(
        1, 2, figsize=(10.4, 4.6), gridspec_kw={"width_ratios": [1.25, 1.7]}
    )
    ax.add_patch(Rectangle((0.1, 0), 0.7, cost, facecolor=GRAY, edgecolor="none"))
    ax.text(
        0.45,
        cost / 2,
        f"\\${cost:.2f}",
        ha="center",
        va="center",
        fontsize=9,
        color=INK,
    )
    base = 0.0
    for key, name, color, price in classes:
        ax.add_patch(
            Rectangle(
                (1.05, base + 0.03),
                0.7,
                mean[key] - 0.06,
                facecolor=color,
                edgecolor="none",
            )
        )
        ax.text(
            1.82,
            base + mean[key] / 2,
            f"{name}\n\\${mean[key]:.2f}, at \\${price:g} per million",
            ha="left",
            va="center",
            fontsize=7.5,
            color=INK,
        )
        base += mean[key]
    ax.text(
        1.4,
        total + 0.15,
        f"\\${total:.2f}",
        ha="center",
        va="bottom",
        fontsize=10,
        color=INK,
        fontweight="bold",
    )
    ax.plot(
        [0.1, 1.05], [total, total], color=INK2, linewidth=0.7, linestyle=(0, (2, 2))
    )
    ax.annotate(
        "",
        (0.45, total),
        (0.45, cost),
        arrowprops=dict(arrowstyle="<->", color=INK2, linewidth=0.9),
    )
    ax.text(
        0.5,
        (total + cost) / 2,
        f"margin\n+\\${total - cost:.2f}",
        ha="left",
        va="center",
        fontsize=8.5,
        color=INK,
        fontweight="bold",
    )
    ax.set_xlim(0, 3.45)
    ax.set_ylim(0, 12)
    ax.set_xticks([0.45, 1.4])
    ax.set_xticklabels(
        ["Server cost:\n8 chips on Spot", "Revenue at the\nlist token price"],
        fontsize=8,
        color=INK,
    )
    ax.set_ylabel("USD per server-hour (8 chips)", color=INK)
    ax.set_title(
        f"Mean of the two replays, {lo} to {hi} s", fontsize=9, color=INK, loc="left"
    )
    style(ax, grid="y")

    bx.axvspan(lo, hi, color=GRID, alpha=0.6, linewidth=0)
    for i, r in enumerate(runs):
        xs = [b["t"] for b in r["bins"]]
        ys = [b["new"] + b["cached"] + b["output"] for b in r["bins"]]
        bx.plot(
            xs,
            ys,
            "-o" if i == 0 else "-s",
            color=VIOLET if i == 0 else MAGENTA,
            linewidth=1.6,
            markersize=4.5,
            label=(
                f"Replay {i + 1}: \\${r['revenue_total']:.2f} "
                "per hour over the shaded window"
            ),
        )
    bx.axhline(cost, color=INK2, linewidth=0.9, linestyle=(0, (4, 3)))
    bx.text(
        110,
        cost + 0.2,
        f"Spot server cost: \\${cost:.2f} per hour",
        fontsize=7.5,
        color=INK,
        ha="left",
    )
    bx.text(
        (lo + hi) / 2,
        11.45,
        f"window of the result, {lo} to {hi} s",
        fontsize=7.5,
        color=INK2,
        ha="center",
    )
    bx.set_xlim(0, runs[0]["bins"][-1]["t"] + A["bin_s"] / 2)
    bx.set_ylim(0, 12)
    bx.set_xlabel(
        "Seconds since the replay started; each marker is "
        f"the revenue of {A['bin_s']} s of finished turns",
        color=INK,
        fontsize=8.5,
    )
    bx.set_ylabel("Revenue, USD per server-hour", color=INK)
    bx.set_title(
        f"Revenue over the replay, {A['concurrency']} sessions in flight",
        fontsize=9,
        color=INK,
        loc="left",
    )
    style(bx, grid="y")
    bx.legend(fontsize=7.5, frameon=False, loc="lower right")
    fig.tight_layout()
    save(fig, out, "agent_profit")


CHARTS = dict(
    pareto_1k_builds=pareto_1k,
    trajectory=trajectory,
    acceptance_by_position=acceptance,
    tasks_tpot_c1=tasks,
    sparsecore_ablation=sc_ablation,
    engram_wait=engram_wait,
    step_breakdown_c96=step_breakdown,
    device_trace_c96=trace,
    profit=profit,
    agent_profit=agent_profit,
)

if __name__ == "__main__":
    out = sys.argv[1]
    os.makedirs(out, exist_ok=True)
    for name in sys.argv[2:] or CHARTS:
        CHARTS[name](out)
