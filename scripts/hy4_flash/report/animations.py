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
"""Draws the animations of docs/reports/hy4_flash_tpu_v6e.md.

Usage: PLOTVENV/bin/python animations.py OUT_DIR [NAME ...]
Writes OUT_DIR/NAME.gif. The timings in engram_overlap and dsa_compaction are
the measured ones the report quotes; block positions and the tokens of
dfly_step are schematic.
"""

import os
import random
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.animation import FuncAnimation, PillowWriter  # noqa: E402
from matplotlib.patches import FancyBboxPatch, Rectangle  # noqa: E402

BLUE, ORANGE, AQUA, YELLOW, GREEN, RED = (
    "#257de0",
    "#f47230",
    "#00b894",
    "#f2a600",
    "#008a17",
    "#ec4647",
)
INK, INK2, GRID, GRAY, LIGHT = "#191919", "#666666", "#e6e6e6", "#b3b3b3", "#f2f2f2"


def bare(ax):
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)


def write(anim, out, name, fps):
    path = os.path.join(out, name + ".gif")
    anim.save(path, writer=PillowWriter(fps=fps), dpi=100)
    plt.close("all")
    print("wrote", path, os.path.getsize(path) // 1024, "KiB")


def engram_overlap(out):
    """A prefill chunk around one Engram layer: the TensorCore copying the host rows
    itself (296 us per layer) against the SparseCores copying them two layers ahead."""
    layer, copy, end = 800, 296, 2700
    fig, axes = plt.subplots(2, 1, figsize=(8.6, 4.3))
    frames = list(range(0, end + 1, 75)) + [end] * 10

    def lane(ax, y, label):
        ax.add_patch(Rectangle((0, y - 0.3), end, 0.6, color=LIGHT, linewidth=0))
        ax.text(-30, y, label, ha="right", va="center", fontsize=8, color=INK)

    def block(ax, y, start, width, now, color, text, hatch=None):
        done = max(0, min(width, now - start))
        if done > 0:
            ax.add_patch(
                Rectangle(
                    (start, y - 0.3),
                    done,
                    0.6,
                    facecolor=color if not hatch else "white",
                    edgecolor=INK2 if hatch else "none",
                    hatch=hatch,
                    linewidth=0.6,
                )
            )
        if done >= width * 0.55:
            ax.text(
                start + width / 2,
                y,
                text,
                ha="center",
                va="center",
                fontsize=7.5,
                color=INK,
            )

    def draw(now):
        for ax in axes:
            ax.clear()
            bare(ax)
            ax.set_xlim(-520, end + 20)
            ax.set_ylim(-0.7, 2.25)
        a, b = axes
        a.set_title(
            "Before: the TensorCore issues the host copies itself and waits for them",
            fontsize=9.5,
            color=INK,
            loc="left",
        )
        lane(a, 1, "TensorCore")
        lane(a, 0, "SparseCores")
        block(a, 1, 0, layer, now, BLUE, "decoder layer")
        block(a, 1, layer, layer, now, BLUE, "decoder layer")
        block(a, 1, 2 * layer, copy, now, None, "copy rows", hatch="////")
        block(a, 1, 2 * layer + copy, layer, now, AQUA, "Engram layer + decoder layer")
        a.text(
            end,
            1.75,
            f"TensorCore not computing: {max(0, min(copy, now - 2 * layer)):.0f} µs",
            ha="right",
            fontsize=8.5,
            color=INK,
        )
        b.set_title(
            "After: the scalar subcores copy the rows while "
            "the TensorCore runs the two layers before",
            fontsize=9.5,
            color=INK,
            loc="left",
        )
        lane(b, 1, "TensorCore")
        lane(b, 0, "SparseCore\nscalar subcores")
        block(b, 1, 0, layer, now, BLUE, "decoder layer")
        block(b, 1, layer, layer, now, BLUE, "decoder layer")
        block(b, 1, 2 * layer, layer, now, AQUA, "Engram layer + decoder layer")
        block(b, 0, 0, copy, now, YELLOW, "copy rows")
        b.text(
            end,
            1.75,
            "TensorCore not computing: 0.7 µs"
            if now >= 2 * layer
            else "TensorCore not computing: 0 µs",
            ha="right",
            fontsize=8.5,
            color=INK,
        )
        if now >= end:
            b.text(
                end,
                -0.62,
                "Per 1,024-token prefill chunk (4 Engram "
                "layers): 1,186 µs of waiting became 0.7 µs",
                ha="right",
                fontsize=8.5,
                color=INK,
            )
        for ax in axes:
            ax.plot([min(now, end)] * 2, [-0.4, 1.4], color=INK, linewidth=1)
        fig.tight_layout()

    write(FuncAnimation(fig, draw, frames=frames), out, "engram_overlap", fps=8)


def dsa_compaction(out):
    """A DSA layer's verify attention at 32k tokens of context: streaming all 64 KV
    blocks against attending 8 compact blocks the SparseCores gathered."""
    rng = random.Random(7)
    blocks, compact = 64, 8
    picks = sorted((rng.randrange(blocks), rng.random()) for _ in range(150))
    fig, ax = plt.subplots(figsize=(8.6, 4.2))
    sweep, gather, attend, hold = 16, 14, 8, 10
    total = sweep + gather + attend + hold

    def draw(f):
        ax.clear()
        bare(ax)
        ax.set_xlim(-1, blocks + 1)
        ax.set_ylim(-3.6, 2.4)
        ax.text(
            0,
            2.0,
            "KV cache of one request: 32k tokens of "
            "context in 64 KV blocks of 512 tokens",
            fontsize=9,
            color=INK,
        )
        read = min(blocks, (f + 1) * blocks // sweep)
        for i in range(blocks):
            ax.add_patch(
                Rectangle(
                    (i + 0.06, 0.6),
                    0.88,
                    1.0,
                    color=BLUE if f < sweep and i < read else LIGHT,
                    alpha=0.35 if f < sweep and i < read else 1,
                    linewidth=0,
                )
            )
        moved = (
            0 if f < sweep else min(len(picks), (f - sweep + 1) * len(picks) // gather)
        )
        for k, (i, r) in enumerate(picks):
            gone = k < moved
            ax.add_patch(
                Rectangle(
                    (i + 0.1 + 0.6 * r, 0.6),
                    0.18,
                    1.0,
                    color=GRAY if gone else ORANGE,
                    linewidth=0,
                )
            )
        if f < sweep:
            ax.text(
                0,
                0.1,
                "Before: the TensorCore streams every block "
                "and masks what IndexPool didn't select: "
                f"{read} of 64 blocks read",
                fontsize=8.5,
                color=INK,
            )
            return
        ax.text(
            0,
            0.1,
            "The SparseCores gather the selected groups "
            "(orange) into compact pages in the same layout",
            fontsize=8.5,
            color=INK,
        )
        ax.text(0, -0.75, "Compact pages", fontsize=9, color=INK)
        filled = moved * compact / len(picks)
        seen = 0 if f < sweep + gather else min(compact, (f - sweep - gather + 1))
        for j in range(compact):
            x = j * 2.2
            ax.add_patch(Rectangle((x, -2.0), 2.0, 1.0, color=LIGHT, linewidth=0))
            part = max(0.0, min(1.0, filled - j))
            if part > 0:
                ax.add_patch(
                    Rectangle((x, -2.0), 2.0 * part, 1.0, color=ORANGE, linewidth=0)
                )
            if j < seen:
                ax.add_patch(
                    Rectangle(
                        (x, -2.0), 2.0, 1.0, fill=False, edgecolor=BLUE, linewidth=2.5
                    )
                )
        if f >= sweep + gather:
            ax.text(
                0,
                -2.6,
                f"After: the TensorCore attends {seen} of "
                "8 compact blocks with the same kernel",
                fontsize=8.5,
                color=INK,
            )
        if f >= sweep + gather + attend:
            ax.text(
                0,
                -3.2,
                "A step of 8 such requests: 418 µs became 134 µs per sparse layer",
                fontsize=9,
                color=INK,
                fontweight="bold",
            )

    fig.tight_layout()
    write(FuncAnimation(fig, draw, frames=total), out, "dsa_compaction", fps=5)


def dfly_step(out):
    """One speculative step of one request, with example values."""
    survival = [0.90, 0.74, 0.58, 0.31, 0.19, 0.08, 0.03]
    threshold = 0.10
    titles = [
        (
            "1. The drafter proposes 7 tokens after "
            "the last accepted token, in one forward"
        ),
        (
            "2. A table learned while serving gives each draft its "
            "chance that it and all drafts before it are accepted"
        ),
        (
            "3. Drafts below the step's threshold are "
            "skipped: the MoE routes them to no expert"
        ),
        (
            "4. With one request, the draft tree gets one branch, "
            "where the runner-up is most likely to take over"
        ),
        "5. The target model verifies the chain and the branch in the same forward",
        (
            "6. The longer accepted path wins: 5 drafts and "
            "1 token from the target, 6 tokens in this step"
        ),
    ]
    chain_ok = [True, True, True, False, None, None, None]
    branch = [("r4", True), ("e5", True), ("e6", False)]
    fig, ax = plt.subplots(figsize=(8.6, 3.7))

    def box(x, y, text, face, edge=None, color=INK, hatch=None):
        ax.add_patch(
            FancyBboxPatch(
                (x - 0.4, y - 0.3),
                0.8,
                0.6,
                boxstyle="round,pad=0.02,rounding_size=0.08",
                facecolor=face,
                edgecolor=edge or face,
                linewidth=1.6,
                hatch=hatch,
            )
        )
        ax.text(x, y, text, ha="center", va="center", fontsize=9, color=color)

    def draw(stage):
        ax.clear()
        bare(ax)
        ax.set_xlim(-1.6, 8.6)
        ax.set_ylim(-2.4, 2.1)
        ax.text(-1.5, 1.75, titles[stage], fontsize=9.3, color=INK)
        box(0, 0.6, "last", INK, color="white")
        ax.text(-1.5, 0.6, "chain", fontsize=8.5, color=INK2, va="center")
        for k in range(7):
            x = k + 1
            skipped = stage >= 2 and survival[k] < threshold
            face = LIGHT if skipped else "#d7e7fa"
            edge = None
            if stage >= 4 and chain_ok[k] is not None:
                edge = GREEN if chain_ok[k] else RED
            if stage >= 5 and k >= 3:
                face, edge = LIGHT, None
            box(
                x,
                0.6,
                "skip" if skipped else f"d{k + 1}",
                face,
                edge,
                color=INK2 if skipped else INK,
                hatch="///" if skipped else None,
            )
            if stage >= 1:
                ax.text(
                    x,
                    0.05,
                    f"{survival[k]:.2f}",
                    ha="center",
                    fontsize=8,
                    color=RED if stage >= 2 and survival[k] < threshold else INK2,
                )
            if stage == 4 and chain_ok[k] is not None:
                ax.text(
                    x,
                    1.05,
                    "accepted" if chain_ok[k] else "rejected",
                    ha="center",
                    fontsize=7.5,
                    color=GREEN if chain_ok[k] else RED,
                )
        if stage >= 1:
            ax.text(-1.5, 0.05, "survival", fontsize=8.5, color=INK2)
        if stage == 2:
            ax.text(
                8.5,
                -0.45,
                f"threshold {threshold:.2f}: the tokens a draft's "
                "verify time would give at this step's rate",
                fontsize=8,
                color=INK2,
                ha="right",
            )
        if stage >= 3:
            ax.text(-1.5, -1.1, "branch", fontsize=8.5, color=INK2, va="center")
            ax.plot([3.0, 3.0, 3.55], [0.3, -1.1, -1.1], color=INK2, linewidth=1)
            for j, (name, ok) in enumerate(branch):
                edge = (GREEN if ok else RED) if stage >= 4 else None
                if stage >= 5 and not ok:
                    continue
                box(4 + j, -1.1, name, "#fde3d3", edge)
                if stage == 4:
                    ax.text(
                        4 + j,
                        -1.65,
                        "accepted" if ok else "rejected",
                        ha="center",
                        fontsize=7.5,
                        color=GREEN if ok else RED,
                    )
            if stage == 3:
                ax.text(
                    3.6,
                    -1.75,
                    "r4: the drafter's second choice at "
                    "depth 4, then its greedy continuation",
                    fontsize=8,
                    color=INK2,
                )
        if stage >= 5:
            box(6, -1.1, "T", "#d5f0d9", GREEN)
            ax.text(
                6.6,
                -1.1,
                "the target's own token\nin place of e6",
                fontsize=8,
                color=INK2,
                va="center",
            )
            ax.text(
                -1.5,
                -2.1,
                "Kept this step: d1 d2 d3 r4 e5 and the "
                "target's token. The chain alone would keep 4.",
                fontsize=8.8,
                color=INK,
            )

    fig.tight_layout()
    write(
        FuncAnimation(fig, draw, frames=[0, 1, 2, 3, 4, 5, 5]),
        out,
        "dfly_step",
        fps=0.4,
    )


ANIMATIONS = dict(
    engram_overlap=engram_overlap, dsa_compaction=dsa_compaction, dfly_step=dfly_step
)

if __name__ == "__main__":
    out = sys.argv[1]
    os.makedirs(out, exist_ok=True)
    for name in sys.argv[2:] or ANIMATIONS:
        ANIMATIONS[name](out)
