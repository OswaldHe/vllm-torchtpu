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
"""Draws the diagrams of Sections 4 and 5 of docs/reports/hy4_flash_tpu_v6e.md.

Each diagram shows what one optimization does. The numbers in the labels are
the measured figures that the report's text gives; the layouts are schematic
unless a label gives a unit on an axis.

Usage: PLOTVENV/bin/python diagrams.py OUT_DIR [NAME ...]
Writes OUT_DIR/NAME.png for every diagram, or only the named ones.
"""

import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, Rectangle  # noqa: E402

BLUE, ORANGE, AQUA, YELLOW, GREEN = (
    "#257de0",
    "#f47230",
    "#00b894",
    "#f2a600",
    "#008a17",
)
INK, INK2, GRID, GRAY, LIGHT = "#191919", "#666666", "#e6e6e6", "#b3b3b3", "#f2f2f2"
PALE_BLUE, PALE_ORANGE = "#cfe2f9", "#fbd9c8"


def bare(ax):
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)


def save(fig, out, name):
    path = os.path.join(out, name + ".png")
    fig.savefig(path, dpi=150, facecolor="white")
    plt.close(fig)
    print("wrote", path)


def box(ax, x, y, w, h, color, text="", text_color="white", size=8, **kw):
    ax.add_patch(
        Rectangle((x, y), w, h, facecolor=color, edgecolor="white", linewidth=1.2, **kw)
    )
    if text:
        ax.text(
            x + w / 2,
            y + h / 2,
            text,
            ha="center",
            va="center",
            fontsize=size,
            color=text_color,
        )


def arrow(ax, a, b, color=INK2, width=1.0):
    ax.add_patch(
        FancyArrowPatch(
            a, b, arrowstyle="-|>", mutation_scale=9, color=color, linewidth=width
        )
    )


def moe_pipeline(out):
    """Three VMEM buffers: two experts' weight copies run ahead of the expert that
    computes."""
    experts, lanes = 6, 3
    fig, ax = plt.subplots(figsize=(8, 2.9))
    bare(ax)
    for e in range(experts):
        y = lanes - 1 - e % lanes
        box(
            ax,
            e - 2,
            y + 0.12,
            2,
            0.76,
            PALE_BLUE,
            f"copy expert {e}",
            INK,
            hatch="///",
        )
        box(ax, e, y + 0.12, 1, 0.76, BLUE, f"expert {e}")
    for lane in range(lanes):
        ax.text(
            -2.15,
            lanes - 1 - lane + 0.5,
            f"VMEM buffer {lane}",
            ha="right",
            va="center",
            fontsize=8,
            color=INK,
        )
    ax.axvspan(2, 3, ymin=0.14, ymax=0.9, color=YELLOW, alpha=0.18, linewidth=0)
    ax.text(
        2.5,
        lanes + 0.12,
        "expert 2 computes while\nexperts 3 and 4 copy",
        ha="center",
        va="bottom",
        fontsize=8,
        color=INK,
    )
    box(ax, -2, -0.72, 0.5, 0.3, PALE_BLUE, hatch="///")
    ax.text(
        -1.4,
        -0.57,
        "DMA of one expert's FP8 weights, HBM to VMEM (7.1 MB)",
        va="center",
        fontsize=8,
        color=INK,
    )
    box(ax, 3.1, -0.72, 0.5, 0.3, BLUE)
    ax.text(
        3.7,
        -0.57,
        "the expert's matmuls on its tokens",
        va="center",
        fontsize=8,
        color=INK,
    )
    arrow(ax, (-2, -0.15), (experts, -0.15))
    ax.text(
        experts + 0.08,
        -0.15,
        "time,\nschematic",
        ha="left",
        va="center",
        fontsize=7.5,
        color=INK2,
    )
    ax.set_xlim(-3.6, experts + 0.9)
    ax.set_ylim(-0.9, lanes + 0.85)
    fig.tight_layout()
    save(fig, out, "moe_expert_pipeline")


def host_round_trip(out):
    """A decode step at concurrency 1 with the Engram hash on the host and on the
    device."""
    before, after = (
        7.9,
        5.1,
    )  # TPOT in ms on the 1k / 1k workload at concurrency 1, no speculation
    idle = before - after
    fig, axes = plt.subplots(2, 1, figsize=(8, 3.9), sharex=True)
    for ax, title in zip(
        axes,
        (
            "Before: the host hashes the newest token. TPOT 7.9 ms",
            (
                "After: a kernel hashes it, and a kernel "
                "reads the rows by DMA. TPOT 5.1 ms"
            ),
        ),
    ):
        bare(ax)
        ax.set_title(title, loc="left", fontsize=9, color=INK)
        ax.text(-0.2, 1.5, "Host", ha="right", va="center", fontsize=8, color=INK)
        ax.text(-0.2, 0.5, "8 chips", ha="right", va="center", fontsize=8, color=INK)
        ax.set_ylim(-0.25, 2.2)
    ax = axes[0]
    t = 0.0
    for step in range(2):
        box(ax, t, 0.1, after, 0.8, BLUE, f"forward pass, step {step + 1}")
        box(ax, t + after, 0.1, idle, 0.8, LIGHT, "chips idle", INK2)
        box(ax, t + after + 0.35, 1.1, idle - 0.7, 0.8, ORANGE, "hash,\nrows")
        arrow(ax, (t + after + 0.17, 0.9), (t + after + 0.17, 1.5), ORANGE, 1.4)
        arrow(ax, (t + before - 0.17, 1.5), (t + before - 0.17, 0.9), ORANGE, 1.4)
        t += before
    ax.text(
        after + 0.1,
        2.0,
        "sampled token up, Engram rows down",
        fontsize=7.5,
        color=INK2,
        va="center",
    )
    ax = axes[1]
    for step in range(3):
        box(ax, step * after, 0.1, after, 0.8, BLUE, f"forward pass, step {step + 1}")
        box(ax, step * after + 0.25, 0.16, 0.9, 0.68, AQUA, "hash,\nDMA", size=7)
    box(
        ax,
        0,
        1.25,
        3 * after,
        0.5,
        PALE_ORANGE,
        "stages where each token's n-gram ids come from; the step doesn't wait",
        INK,
        size=7.5,
    )
    ax.set_xlim(-1.1, 2 * before + 0.3)
    axes[0].tick_params(length=0)
    ax.set_xticks(range(0, 16, 2))
    ax.tick_params(colors=INK2, labelsize=8, length=3)
    ax.spines["bottom"].set_visible(True)
    ax.spines["bottom"].set_color(INK2)
    ax.set_xlabel("ms", fontsize=8.5, color=INK)
    fig.tight_layout()
    save(fig, out, "engram_host_round_trip")


def two_shot_all_reduce(out):
    """The two rounds of a two-shot all-reduce on 8 chips, and the measured time of each
    phase."""
    fig = plt.figure(figsize=(8, 4.4))
    top = fig.add_axes([0.02, 0.36, 0.96, 0.62])
    bare(top)
    states = (
        ("Each chip holds its own\npartial sum", lambda chip, piece: PALE_ORANGE),
        (
            "After the reduce-scatter:\nchip i holds the full sum of slice i",
            lambda chip, piece: ORANGE if chip == piece else LIGHT,
        ),
        (
            "After the all-gather:\nevery chip holds every summed slice",
            lambda chip, piece: ORANGE,
        ),
    )
    for k, (title, color) in enumerate(states):
        x0 = k * 11.5
        for chip in range(8):
            for piece in range(8):
                top.add_patch(
                    Rectangle(
                        (x0 + chip, 7 - piece),
                        0.9,
                        0.9,
                        facecolor=color(chip, piece),
                        edgecolor="white",
                        linewidth=0.5,
                    )
                )
            top.text(
                x0 + chip + 0.45,
                -0.45,
                str(chip),
                ha="center",
                va="center",
                fontsize=7,
                color=INK2,
            )
        top.text(x0 + 4, 8.4, title, ha="center", va="bottom", fontsize=8.5, color=INK)
        top.text(
            x0 + 4, -1.3, "chip", ha="center", va="center", fontsize=7.5, color=INK2
        )
        if k < 2:
            arrow(top, (x0 + 8.4, 4), (x0 + 11.1, 4), INK, 1.4)
            top.text(
                x0 + 9.75,
                4.5,
                ("round 1", "round 2")[k],
                ha="center",
                va="bottom",
                fontsize=8,
                color=INK,
            )
    top.text(
        -0.6,
        4,
        "8 slices of the tensor",
        rotation=90,
        ha="center",
        va="center",
        fontsize=7.5,
        color=INK2,
    )
    top.set_xlim(-1.2, 31.5)
    top.set_ylim(-1.9, 10.6)
    ax = fig.add_axes([0.1, 0.11, 0.86, 0.16])
    phases = (
        ("barrier: every chip's\nkernel has started", 3.3, GRAY),
        ("round 1:\nreduce-scatter", 3.3, ORANGE),
        ("round 2:\nall-gather", 3.7, YELLOW),
        ("launch", 0.5, INK2),
    )
    t = 0.0
    for name, us, color in phases:
        ax.barh(
            0, us, left=t, height=0.7, color=color, edgecolor="white", linewidth=1.2
        )
        ax.text(
            t + us / 2,
            0,
            f"{us} µs" if us > 1 else "",
            ha="center",
            va="center",
            fontsize=8,
            color="white" if color in (ORANGE, INK2) else INK,
        )
        ax.text(
            t + us / 2, 0.5, name, ha="center", va="bottom", fontsize=7.5, color=INK
        )
        t += us
    ax.set_xlim(0, 11.2)
    ax.set_ylim(-0.4, 1.3)
    ax.set_yticks([])
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(INK2)
    ax.tick_params(colors=INK2, labelsize=8)
    ax.set_xlabel(
        "µs of one two-shot all-reduce of 16 rows x "
        "3,072 values as a kernel of its own (10.8 µs)",
        fontsize=8.5,
        color=INK,
    )
    save(fig, out, "two_shot_all_reduce")


def verify_row_blocks(out):
    """Eight verify windows in their own 128-row blocks, and in one shared 64-row
    block."""
    windows, rows = 8, 6
    fig, ax = plt.subplots(figsize=(8, 3.3))
    bare(ax)
    for w in range(windows):
        ax.add_patch(
            Rectangle(
                (w * 1.25, 0), 1, 128, facecolor=LIGHT, edgecolor=GRAY, linewidth=0.6
            )
        )
        ax.add_patch(
            Rectangle((w * 1.25, 128 - rows), 1, rows, facecolor=BLUE, edgecolor="none")
        )
    ax.text(
        4.9,
        139,
        "Before: each window has its own block of 128 query rows",
        ha="center",
        fontsize=8.5,
        color=INK,
    )
    ax.text(
        4.9,
        -9,
        "48 of 1,024 rows hold a query",
        ha="center",
        va="top",
        fontsize=8,
        color=INK,
    )
    x0 = 14.5
    ax.add_patch(
        Rectangle((x0, 64), 1, 64, facecolor=LIGHT, edgecolor=GRAY, linewidth=0.6)
    )
    for w in range(windows):
        ax.add_patch(
            Rectangle(
                (x0, 128 - (w + 1) * rows),
                1,
                rows,
                facecolor=(BLUE, AQUA)[w % 2],
                edgecolor="none",
            )
        )
    ax.text(
        x0 + 0.5,
        139,
        "After: 8 windows share\none block of 64 rows",
        ha="center",
        fontsize=8.5,
        color=INK,
    )
    ax.text(
        x0 + 0.5,
        -9,
        "48 of 64 rows hold a query",
        ha="center",
        va="top",
        fontsize=8,
        color=INK,
    )
    ax.text(
        7.7,
        -34,
        "Selection per sparse layer for 64 verify windows at 8k tokens of context: "
        "1,847 µs before, 283 µs after",
        ha="center",
        va="top",
        fontsize=8.5,
        color=INK,
    )
    ax.annotate(
        "one verify window:\n1 token and 5 drafts",
        xy=(0.5, 125),
        xytext=(-1.9, 70),
        fontsize=7.5,
        color=INK2,
        ha="center",
        arrowprops=dict(arrowstyle="-", color=INK2, linewidth=0.7),
    )
    arrow(ax, (10.6, 96), (13.6, 96), INK, 1.4)
    ax.set_xlim(-3.2, 18.6)
    ax.set_ylim(-52, 160)
    fig.tight_layout()
    save(fig, out, "verify_row_blocks")


def indexpool_split(out):
    """The IndexPool selection of one sparse layer, on the TensorCore alone and split
    with the SparseCores."""
    alone, split = (
        897,
        566,
    )  # µs per sparse layer, one 1,024-token prefill chunk at 32k tokens of context
    fig = plt.figure(figsize=(8, 4.2))
    top = fig.add_axes([0.02, 0.74, 0.96, 0.24])
    bare(top)
    for b in range(16):
        box(top, b * 1.05, 0, 1, 1, ORANGE if b < 10 else BLUE, str(b + 1), size=7.5)
    top.text(
        5.2,
        1.25,
        "10 of the 16 blocks of query rows: selected by the SparseCores",
        ha="center",
        fontsize=8,
        color=INK,
    )
    top.text(
        13.6,
        1.25,
        "6 blocks: selected by the TensorCore",
        ha="center",
        fontsize=8,
        color=INK,
    )
    top.set_xlim(-4.2, 17.6)
    top.set_ylim(-0.2, 1.9)
    ax = fig.add_axes([0.2, 0.13, 0.77, 0.54])
    box(ax, 0, 3.1, alone, 0.75, BLUE, "score and select all 16 blocks")
    ax.text(alone + 8, 3.48, f"{alone} µs", va="center", fontsize=8.5, color=INK)
    first, merge = 190, 40  # schematic phase lengths inside the split bars
    box(
        ax,
        0,
        1.3,
        first,
        0.75,
        PALE_BLUE,
        "score 10 blocks,\nwrite sort keys",
        INK,
        size=7.5,
    )
    box(ax, first, 1.3, split - first - merge, 0.75, BLUE, "score and select 6 blocks")
    box(ax, split - merge, 1.3, merge, 0.75, GRAY)
    ax.annotate(
        "merge the\nmask words",
        xy=(split - merge / 2, 1.3),
        xytext=(split + 70, 0.75),
        fontsize=7.5,
        color=INK,
        ha="center",
        va="center",
        arrowprops=dict(arrowstyle="-", color=INK2, linewidth=0.7),
    )
    box(
        ax,
        first,
        0.2,
        split - first - merge,
        0.75,
        ORANGE,
        "byte-histogram select of 10 blocks",
    )
    ax.text(split + 8, 1.68, f"{split} µs", va="center", fontsize=8.5, color=INK)
    for y, name in (
        (3.48, "TensorCore only"),
        (1.68, "Split: TensorCore"),
        (0.58, "Split: 32 vector subcores\nof the 2 SparseCores"),
    ):
        ax.text(-12, y, name, ha="right", va="center", fontsize=8, color=INK)
    ax.axhline(2.6, color=GRID, linewidth=0.8)
    ax.set_xlim(0, 1000)
    ax.set_ylim(0, 4.05)
    ax.set_yticks([])
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(INK2)
    ax.tick_params(colors=INK2, labelsize=8)
    ax.set_xlabel(
        "µs of selection per sparse layer, one 1,024-token "
        "prefill chunk at 32k tokens of context",
        fontsize=8.5,
        color=INK,
    )
    save(fig, out, "indexpool_selection_split")


def token_memory(out):
    """The drafter's token memory: the suffix match in a request's history, and when the
    search runs."""
    history = [
        "def",
        "sort_items",
        "(",
        "items",
        ",",
        "key",
        ")",
        ":",
        "...",
        "result",
        "=",
        "sort_items",
        "(",
    ]
    drafts = ["items", ",", "key", ")"]
    fig = plt.figure(figsize=(8, 4.4))
    ax = fig.add_axes([0.02, 0.36, 0.96, 0.63])
    bare(ax)
    x, spans = 0.0, []
    for i, tok in enumerate(history + drafts):
        w = 0.55 + 0.13 * len(tok)
        if i >= len(history):
            color, ink, kw = "#d6efd9", INK, dict(hatch="///")
        elif i in (1, 2, 11, 12):
            color, ink, kw = YELLOW, INK, {}
        elif 3 <= i <= 6:
            color, ink, kw = GREEN, "white", {}
        else:
            color, ink, kw = LIGHT, INK, {}
        box(ax, x, 0, w, 1, color, tok, ink, size=8, **kw)
        spans.append((x, x + w))
        x += w + 0.06
    mid = lambda a, b: (spans[a][0] + spans[b][1]) / 2  # noqa: E731
    ax.text(
        mid(11, 12),
        -0.35,
        "the request's\nlast tokens",
        ha="center",
        va="top",
        fontsize=8,
        color=INK,
    )
    ax.text(
        mid(1, 2),
        -0.35,
        "their latest earlier\noccurrence",
        ha="center",
        va="top",
        fontsize=8,
        color=INK,
    )
    ax.text(
        mid(3, 6),
        -0.35,
        "the tokens that\nfollowed it",
        ha="center",
        va="top",
        fontsize=8,
        color=INK,
    )
    ax.text(
        mid(13, 16),
        -0.35,
        "returned as\nextra drafts",
        ha="center",
        va="top",
        fontsize=8,
        color=INK,
    )
    ax.add_patch(
        FancyArrowPatch(
            (mid(11, 12), 1.08),
            (mid(1, 2), 1.08),
            connectionstyle="arc3,rad=0.28",
            arrowstyle="-|>",
            mutation_scale=9,
            color=INK2,
            linewidth=1.0,
        )
    )
    ax.text(
        (mid(11, 12) + mid(1, 2)) / 2,
        2.75,
        "1. search the history for the request's last 2 to 8 tokens",
        ha="center",
        fontsize=8,
        color=INK,
    )
    arrow(ax, (mid(3, 6), -1.75), (mid(13, 16), -1.75), GREEN, 1.3)
    ax.text(
        (mid(3, 6) + mid(13, 16)) / 2,
        -1.6,
        "2. copy what followed",
        ha="center",
        va="bottom",
        fontsize=8,
        color=INK,
    )
    ax.text(
        spans[0][0],
        3.75,
        "One request's history on the device (example tokens)",
        fontsize=8.5,
        color=INK,
    )
    ax.set_xlim(-0.2, x + 0.1)
    ax.set_ylim(-2.1, 4.3)
    low = fig.add_axes([0.2, 0.04, 0.77, 0.27])
    bare(low)
    box(low, 0, 1.15, 7, 0.7, BLUE, "the drafter's layers")
    box(low, 7, 1.15, 2.2, 0.7, AQUA, "drafts to the\nverify pass", size=7.5)
    box(low, 0.6, 0.15, 1.9, 0.7, ORANGE, "search: 4 to 8 µs")
    low.annotate(
        "the TensorCore waits 0.1 µs\nfor the result",
        xy=(7, 1.15),
        xytext=(5.2, 0.5),
        fontsize=7.5,
        color=INK,
        ha="center",
        va="center",
        arrowprops=dict(arrowstyle="-", color=INK2, linewidth=0.7),
    )
    low.text(-0.15, 1.5, "TensorCore", ha="right", va="center", fontsize=8, color=INK)
    low.text(
        -0.15,
        0.5,
        "One vector subcore\nof a SparseCore",
        ha="right",
        va="center",
        fontsize=8,
        color=INK,
    )
    arrow(low, (0, -0.05), (9.2, -0.05))
    low.text(
        9.25,
        -0.05,
        "time,\nschematic",
        ha="left",
        va="center",
        fontsize=7.5,
        color=INK2,
    )
    low.set_xlim(0, 10.2)
    low.set_ylim(-0.3, 2.0)
    save(fig, out, "drafter_token_memory")


DIAGRAMS = dict(
    moe_expert_pipeline=moe_pipeline,
    engram_host_round_trip=host_round_trip,
    two_shot_all_reduce=two_shot_all_reduce,
    verify_row_blocks=verify_row_blocks,
    indexpool_selection_split=indexpool_split,
    drafter_token_memory=token_memory,
)

if __name__ == "__main__":
    out = sys.argv[1]
    os.makedirs(out, exist_ok=True)
    for name in sys.argv[2:] or DIAGRAMS:
        DIAGRAMS[name](out)
