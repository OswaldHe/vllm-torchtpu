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
"""Before/after speed tables from saved `vllm bench serve` JSON results.

Usage: python -I sc2/tools/tables.py > sc2/SPEED_TABLES.md
Reads bench_hy4/*.json (run from the kit directory).
"""
import os
KIT = os.environ.get("HY4_KIT") or os.path.abspath(
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "../..")
)

import json
import os
import sys

D = "bench_hy4"
CFG = [(1024, 1), (1024, 8), (1024, 32), (8192, 1), (8192, 8), (16384, 1),
       (16384, 2), (16384, 8), (32768, 1), (32768, 2), (32768, 8)]


HEADER = """
## Where the SparseCore runs in the final build (N2, `04ac55fd`, defaults)

| # | work on the SparseCore | SparseCore units | kernel | active in | TensorCore work it overlaps | switch (off value) | since |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | Engram reads: copy each Engram layer's hashed n-gram embedding rows from pinned host memory into HBM | scalar subcores | `kernels/hy_v4_flash/engram_gather.py` | the 4 Engram layers (1, 11, 21, 31) in steps of 256+ tokens: every prefill chunk, decode batches of 22+ requests | the layers before each Engram layer (from the preceding DSA layer's attention) | `LIBTPU_INIT_ARGS` overlap flag (omit it) | kSC6, already in B0 |
| 2 | DSA indexer top-k selection, split by row blocks: the SparseCores radix-select 10/16 of the blocks, the TensorCore scores and selects the rest, results merged | 2 SparseCores × 16 vector subcores | `kernels/hy_v4_flash/indexpool_sc.py` (+ `indexpool.py`) | the 12 DSA layers (0, 1, 5, 9, …, 41) in steps of 256+ tokens: every prefill chunk, decode batches of 22+ requests | the TensorCore's share of the same selection | `TPU_HY4_INDEXPOOL_SC_SHARE` (0) | `e75ece82`–`fa50bee8` |
| 3 | DSA sparse KV retrieval for verify windows: gather each window's selected KV groups into compact pages, in two runs | 2 SparseCores × 16 vector subcores | `kernels/hy_v4_flash/dsa_compact_sc.py` | the 12 DSA layers in decode (verify) steps of 32+ tokens, i.e. 3+ concurrent requests (6 tokens each) | the TensorCore attends run 1's pages while the SparseCores copy run 2 | `TPU_HY4_DSA_SC_COMPACT` (0; 1 = one run, no overlap), `TPU_HY4_DSA_SC_COMPACT_MIN_TOKENS` (32) | `c64b8028`–`6ba7a232`, `04ac55fd` |

Everything else runs on the TensorCore: the 30 sliding-window layers, MoE routing/dispatch/experts, iHC, the
DFly drafter (including the int8 lm_head), verification and sampling, and dequantization. SparseCore versions of
the router, iHC, dequantization and decode-sized Engram reads were measured and rejected (REPORT §6). Decode steps
of 1–2 requests (6 or 12 tokens, the 16-token program) make no SparseCore call: any program that contains one
idles the TensorCore ~22 µs per target step and ~17 µs per drafter step, more than one window can win back.

## How to read these tables

- B0 → N2 (section 1) is the whole sc2 work: the three SparseCore paths above **plus** TensorCore-only changes
  (verify windows in shared selection blocks, early-exit radix, right-sized blocks, int8 drafter head,
  vocab-parallel verify). B0 already has SparseCore path 1. Section 2 isolates SparseCore paths 2 and 3 (one switch
  off, same tree, fresh server start); section 3 isolates path 1.
- **Median ITL** is the speed measure: with DFly each streamed chunk is one verify step, so it is the step time and
  does not depend on acceptance. Output tok/s, TPOT and E2E latency are speed × acceptance length. Greedy c1 rows
  have equal acceptance in both runs, so all their columns measure speed. At c2–c32 greedy, near-tie flips between
  builds move acceptance (see the acceptance column), and at temperature 0.9 sampling noise on 3–32 prompts moves
  it a lot (8k c1: 1.51 → 2.21), so those tok/s changes overstate or understate speed.
- **TTFT at c1** is one request's prefill. At c8 and up, TTFT includes queueing behind the other requests' prefill
  chunks, which depends on scheduling as much as on speed.
- Section 2 runs are on tree `a0c0b1a3`, where compaction still ran in every program, c1 included; there it cost
  1–3% at c1, which is why `04ac55fd` turned it off below 32 tokens. Noise: two starts of one build agree within
  ±0.4% (best) to ±2% (1k c1) in median ITL.
- Section 3 is the older non-DFly setup (10k context); its TPOT column is the per-token step time there.
"""


def load(name):
    p = os.path.join(D, name)
    return json.load(open(p)) if os.path.exists(p) else None


def label(isl, c):
    return f"{isl // 1024}k/1k c{c}"


def pct(a, b):
    return f"{(b - a) / a * 100:+.1f}%"


def f(v, nd=1):
    return f"{v:,.{nd}f}"


# (key, header, decimals, higher is better)
THRU = [("output_throughput", "output tok/s", 1, True),
        ("total_token_throughput", "total tok/s (in+out)", 0, True),
        ("request_throughput", "requests/s", 3, True)]
LAT = [("median_ttft_ms", "TTFT median (ms)", 1, False),
       ("median_tpot_ms", "TPOT median (ms)", 2, False),
       ("median_itl_ms", "ITL median (ms)", 2, False),
       ("median_e2el_ms", "E2E latency median (ms)", 0, False)]
TAIL = [("p99_ttft_ms", "TTFT p99 (ms)", 1, False),
        ("p99_itl_ms", "ITL p99 (ms)", 2, False),
        ("p99_e2el_ms", "E2E latency p99 (ms)", 0, False),
        ("mean_itl_ms", "ITL mean (ms)", 2, False),
        ("spec_decode_acceptance_length", "acceptance length", 2, True)]


def table(title, rows, metrics, a_name, b_name):
    """rows: list of (label, result_a, result_b)."""
    print(f"\n#### {title}\n")
    hdr = ["config"] + [h for _, h, _, _ in metrics]
    print("| " + " | ".join(hdr) + " |")
    print("| --- |" + " ---: |" * len(metrics))
    for lab, a, b in rows:
        if a is None or b is None:
            continue
        cells = [lab]
        for k, _, nd, _ in metrics:
            cells.append(f"{f(a[k], nd)} → {f(b[k], nd)} ({pct(a[k], b[k])})")
        print("| " + " | ".join(cells) + " |")
    print(f"\nEach cell: {a_name} → {b_name} (change).")


def matrix(prefix, tag_a, tag_b, cfgs=CFG):
    rows = []
    for isl, c in cfgs:
        if prefix == "t0":
            na, nb = f"t0_isl{isl}_c{c}{tag_a}.json", f"t0_isl{isl}_c{c}{tag_b}.json"
        else:
            na = f"isl{isl}_osl1024_c{c}{tag_a}.json"
            nb = f"isl{isl}_osl1024_c{c}{tag_b}.json"
        rows.append((label(isl, c), load(na), load(nb)))
    return rows


def three(title, rows, a, b):
    table(f"{title}: throughput (higher is better)", rows, THRU, a, b)
    table(f"{title}: latency, medians (lower is better)", rows, LAT, a, b)
    table(f"{title}: tails, mean ITL and acceptance", rows, TAIL, a, b)


def main():
    os.chdir(f"{KIT}")
    sys.stdout.reconfigure(encoding="utf-8")
    print("# Hy4-Flash on v6e-8: before/after speed tables\n")
    print("Generated by `sc2/tools/tables.py` from `bench_hy4/*.json` (saved `vllm bench serve` results).")
    print(HEADER)

    print("\n## 1. Whole sc2 work: B0 (`3e8e9c6a`) → N2 (`04ac55fd`)")
    three("Greedy, random rows, ISL × 1,024 output", matrix("t0", "B0", "N2"), "B0", "N2")
    three("Temperature 0.9, random rows, ISL × 1,024 output",
          matrix("t9", "B0", "N2"), "B0", "N2")
    sb = [("greedy c1 (80 prompts)", load("specbench_c1_B0.json"), load("specbench_c1_N2.json")),
          ("greedy c32 (480 prompts)", load("specbench_c32_B0.json"), load("specbench_c32_N2.json")),
          ("t0.9 c32 (480 prompts)", load("specbench_c32_B0t9.json"), load("specbench_c32_N2t9.json"))]
    three("Spec-Bench, 512 output tokens", sb, "B0", "N2")

    sc_cfg = [x for x in CFG if x[1] != 2]
    print("\n## 2. SparseCore switches alone, same tree (`a0c0b1a3`), greedy")
    three("SparseCore KV compaction: X_c0 (off) → E5 (on)",
          matrix("t0", "X_c0", "E5", sc_cfg), "X_c0", "E5")
    three("SparseCore selection share: X_s0 (off) → E5 (on)",
          matrix("t0", "X_s0", "E5", sc_cfg), "X_s0", "E5")
    three("Two-run TC/SC pipelining: X_c1 (one run) → E5 (two runs)",
          matrix("t0", "X_c1", "E5", sc_cfg), "X_c1", "E5")

    print("\n## 3. SparseCore Engram reads: k61 (off) → kSC6 (on), no DFly, 10k context")
    eng = []
    for isl, cs in ((1024, (1, 8, 32, 64)), (8192, (1, 8, 16, 32))):
        for c in cs:
            eng.append((label(isl, c), load(f"isl{isl}_osl1024_c{c}k61c{c}a.json"),
                        load(f"isl{isl}_osl1024_c{c}kSC6c{c}a.json")))
    table("throughput (higher is better)", eng, THRU, "k61", "kSC6")
    table("latency, medians (lower is better)", eng,
          [m for m in LAT if m[0] != "median_itl_ms"], "k61", "kSC6")


if __name__ == "__main__":
    main()
