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
"""Collects the report's measured numbers into measured.json.

Usage: python collect.py KIT EVALS OUT.json [agent_sessions]
With `agent_sessions`, only that key of an existing OUT.json is read again
(the two steady-state session replays; needs no xprof).
KIT is the benchmark kit directory of this folder's scripts (bench_hy4/sweep_TAG
and dfx/runs/TAG/prof), EVALS the directory of the first measurements
(bench_hy4/isl1024_osl1024_cN_TAG.json). The profile parts need xprof (the
repo's venv). docs/reports/hy4_flash_tpu_v6e.md is drawn from the output by
figures.py.
"""

import bisect
import collections
import glob
import json
import os
import statistics
import sys

KIT, EVALS, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
ONLY = sys.argv[4:]
LIST = {"input": 0.07, "output": 0.281}  # USD per million tokens, OpenRouter list
CACHED_LIST = 0.003  # USD per million cached input tokens, OpenRouter list
LOWEST = {"input": 0.035, "output": 0.1405}
CHIP_HOUR = {
    "Spot": 0.573957,
    "3-year commitment": 1.22,
    "DWS Flex-start": 1.35,
    "1-year commitment": 1.89,
    "On demand": 2.70,
}


def load(path):
    with open(path) as f:
        d = json.load(f)
    return {
        "date": d["date"],
        "output_tok_s": round(d["output_throughput"], 2),
        "total_tok_s": round(d["total_token_throughput"], 1),
        "tpot_ms": round(d["median_tpot_ms"], 3),
        "ttft_ms": round(d["median_ttft_ms"], 1),
        "per_user_tok_s": round(1000 / d["median_tpot_ms"], 1),
        "tokens_per_step": round(d.get("spec_decode_acceptance_length") or 0, 3),
        "completed": d["completed"],
        "failed": d["failed"],
    }


def sweep(tag, isl=1024, base=None):
    rows = []
    for p in glob.glob(f"{base or KIT}/bench_hy4/sweep_{tag}/sonnet_isl{isl}_c*.json"):
        rows.append(dict(load(p), concurrency=int(p.rsplit("_c", 1)[1].split(".")[0])))
    return sorted(rows, key=lambda r: r["concurrency"])


def first(tag):
    """The random 1k / 1k rows of an early build (EVALS); the faster of repeated
    runs."""
    best = {}
    for c in (1, 8, 32, 64):
        prefix = f"isl1024_osl1024_c{c}"
        for p in glob.glob(f"{EVALS}/bench_hy4/{prefix}*.json"):
            if not os.path.basename(p)[len(prefix) :].lstrip("_").startswith(tag):
                continue
            r = dict(load(p), concurrency=c, file=os.path.basename(p))
            if c not in best or r["output_tok_s"] > best[c]["output_tok_s"]:
                best[c] = r
    return [best[c] for c in sorted(best)]


def revenue(row, prices):
    """USD per server-hour for 1k / 1k chat traffic: input tok/s equals output tok/s."""
    inp = row["total_tok_s"] - row["output_tok_s"]
    return (inp * prices["input"] + row["output_tok_s"] * prices["output"]) * 3600 / 1e6


# --- Agent sessions: warm-started replay at concurrency 64, list prices ---
AGENT_RUNS, AGENT_WINDOW, AGENT_BIN = ("FPQ96a", "FPQ96b"), (300, 700), 50


def agent_run(tag):
    """One replay: its steady-state window and its revenue in 50 s bins. A
    turn counts where it ends; a token bills as cached when the server read
    it from a cache and as new input when the server computed it."""
    path = f"{KIT}/bench_hy4/agentic_{tag}/c64.json"
    if not os.path.exists(path):
        path = f"{EVALS}/bench_hy4/profit_2026-12-28/agentic_{tag}/c64.json"
    with open(path) as f:
        d = json.load(f)
    reqs = [
        q for q in d["requests"] if q.get("status") == 200 and q.get("output_tokens")
    ]
    t0 = min(q["start"] for q in reqs)
    price = {"new": LIST["input"], "cached": CACHED_LIST, "output": LIST["output"]}

    def tokens(qs):
        hit = sum(q["cached_tokens"] or 0 for q in qs)
        return {
            "new": sum(q["input_tokens"] for q in qs) - hit,
            "cached": hit,
            "output": sum(q["output_tokens"] for q in qs),
        }

    def dollars(tok, seconds):
        return {k: 3600 * tok[k] * price[k] / 1e6 / seconds for k in tok}

    a, b = AGENT_WINDOW
    win = [q for q in reqs if a <= q["end"] - t0 < b]
    tok = tokens(win)
    rev = dollars(tok, b - a)
    bins = []
    for lo in range(0, int(d["issue_window_s"]), AGENT_BIN):
        part = dollars(
            tokens([q for q in reqs if lo <= q["end"] - t0 < lo + AGENT_BIN]), AGENT_BIN
        )
        bins.append(
            {"t": lo + AGENT_BIN / 2, **{k: round(v, 3) for k, v in part.items()}}
        )
    return {
        "tag": tag,
        "turns": len(win),
        "failed": d["failed"],
        "turns_per_s": round(len(win) / (b - a), 3),
        "per_turn": {k: round(v / len(win), 1) for k, v in tok.items()},
        "tok_s": {k: round(v / (b - a), 1) for k, v in tok.items()},
        "revenue": {k: round(v, 3) for k, v in rev.items()},
        "revenue_total": round(sum(rev.values()), 3),
        "ttft_ms": round(statistics.median(1000 * q["ttft"] for q in win), 1),
        "tpot_ms": round(
            statistics.median(1000 * q["tpot"] for q in win if q.get("tpot")), 2
        ),
        "tokens_per_step": round(d["spec_decode_acceptance_length"], 3),
        "bins": bins,
    }


def agent_sessions():
    runs = [agent_run(tag) for tag in AGENT_RUNS]
    return {
        "concurrency": 64,
        "window_s": list(AGENT_WINDOW),
        "bin_s": AGENT_BIN,
        "spot_cost": round(8 * CHIP_HOUR["Spot"], 4),
        "runs": runs,
    }


def write(out):
    with open(OUT, "w") as f:  # one top-level key per line
        f.write(
            "{\n"
            + ",\n".join(f"{json.dumps(k)}: {json.dumps(v)}" for k, v in out.items())
            + "\n}\n"
        )
    print("wrote", OUT)


if ONLY == ["agent_sessions"]:
    with open(OUT) as f:
        saved = json.load(f)
    write(dict(saved, agent_sessions=agent_sessions()))
    sys.exit(0)

# --- Pareto fronts, sonnet or random 1k / 1k ---
final = sweep("RPT")
pareto = {
    "Baseline build, Dec 18 (no speculative decoding)": first("basefix"),
    "Pallas kernels, Dec 19 (no speculative decoding)": first("k54"),
    "Kernels of Dec 24 (no speculative decoding)": sweep("CNS"),
    "With the DFly drafter, Dec 24": sweep("P128S") + sweep("PFS96"),
    "Final configuration with the DFly drafter, Dec 26": final,
}
by_length = {f"{isl // 1024}k": sweep("RPT", isl) for isl in (1024, 8192, 16384, 32768)}

# --- Speed over time: (tag, source dir, what changed) ---
MILESTONES = [
    (
        "basefix",
        "plain",
        "7fd6ddda",
        "Baseline build: XLA ops, shared sparse-MLA kernel, SparseCore gathers",
    ),
    (
        "k20full",
        "plain",
        "4568fafc",
        (
            "Attention, IndexPool and iHC as Pallas "
            "kernels; FP8 linears as bf16; parameter banks"
        ),
    ),
    ("k37", "plain", "12f8b958", "Routing and dense-expert MoE kernels"),
    ("k54", "plain", "a88219a5", "Every block as a Pallas kernel; Pallas all-reduces"),
    (
        "k57",
        "plain",
        "4a5a9ab0",
        "Engram hash on the device, rows by DMA from pinned host memory",
    ),
    (
        "k61",
        "plain",
        "ca056d4a",
        "Expert placement, all-reduce inside producer kernels, shift index math",
    ),
    ("kSC6", "plain", "fb3a7a39", "Engram prefill reads on the SparseCores"),
    (
        "kDF5full",
        "dfly-random",
        "939699f0",
        "DFly drafter (5 drafts), sampled random prompts",
    ),
]
timeline = []
for tag, kind, commit, what in MILESTONES:
    rows = {r["concurrency"]: r for r in first(tag)}
    timeline.append(
        {
            "tag": tag,
            "kind": kind,
            "commit": commit,
            "what": what,
            "date": rows[1]["date"],
            "c1": rows[1],
            "c64": rows.get(64),
        }
    )
SONNET = [
    ("SW7", "2c9d643a", "7 drafts, adaptive skipping, retrained correction", EVALS),
    ("CT7", "6f801f04", "Same configuration, sweep to 256 requests", KIT),
    (
        "AK",
        "32d15cb5",
        (
            "Greedy tokens from vocabulary shards, two-stage "
            "verify kernel, every draft verified above 64 rows"
        ),
        KIT,
    ),
    ("SPON2", "95f6eae3", "Split iHC streams (sequence parallelism)", KIT),
    ("P128S", "4b1e5712", "Sweep of Dec 24", KIT),
    ("RR2", "c9146ac9", "Routing before the all-gather", KIT),
    (
        "KW",
        "2187327d",
        "One attention call per layer, window keys in 64-key pieces",
        KIT,
    ),
    ("FR2", "4d64b231", "Gated attention output reduce-scattered in its kernel", KIT),
    (
        "EG",
        "53eed0da",
        (
            "IndexPool tiles in one pass, selection split "
            "between chips, Engram rows spread in a kernel"
        ),
        KIT,
    ),
    (
        "LR3",
        "5dee8664",
        "Co-activation expert placement, MoE rows in the latent width",
        KIT,
    ),
    ("RPT", "b2890a2e", "Final sweep", KIT),
]
for tag, commit, what, base in SONNET:
    rows = {r["concurrency"]: r for r in sweep(tag, base=base)}
    timeline.append(
        {
            "tag": tag,
            "kind": "dfly-sonnet",
            "commit": commit,
            "what": what,
            "date": min(r["date"] for r in rows.values()),
            "c1": rows.get(1),
            "c64": rows.get(64),
            "c96": rows.get(96),
            "c128": rows.get(128),
        }
    )

# --- Profit, sonnet 1k / 1k chat billing ---
profit = [
    {
        "concurrency": r["concurrency"],
        "per_user_tok_s": r["per_user_tok_s"],
        "output_tok_s": r["output_tok_s"],
        "ttft_ms": r["ttft_ms"],
        "revenue_list": round(revenue(r, LIST), 2),
        "revenue_lowest": round(revenue(r, LOWEST), 2),
    }
    for r in final
]
profit_ns = [
    {
        "concurrency": r["concurrency"],
        "per_user_tok_s": r["per_user_tok_s"],
        "revenue_list": round(revenue(r, LIST), 2),
    }
    for r in sweep("CNS")
]

# --- Draft counts at high concurrency: (drafts, correction, commit, tag) ---
DRAFTS = [
    (7, "retrained", "5dee8664", "LR3"),
    (6, "retrained", "170c3bff", "K6R"),
    (5, "checkpoint", "5dee8664", "KF5"),
]
draft_counts = [
    {
        "drafts": k,
        "correction": corr,
        "commit": commit,
        "rows": [dict(r, revenue_list=round(revenue(r, LIST), 2)) for r in sweep(tag)],
    }
    for k, corr, commit, tag in DRAFTS
]

out = {
    "pareto_1k": pareto,
    "by_length": by_length,
    "timeline": timeline,
    "profit": profit,
    "draft_counts": draft_counts,
    "profit_no_speculation": profit_ns,
    "server_hour": {k: round(v * 8, 2) for k, v in CHIP_HOUR.items()},
    "prices": {"list": LIST, "lowest": LOWEST},
    "agent_sessions": agent_sessions(),
}

# --- Device profiles (rank 0) ---
FAMILIES = [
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
    for fam, keys in FAMILIES:
        if name.startswith(keys):
            return fam
    return "Other"


def device_events(profile):
    from xprof.convert import raw_to_tool_data

    pb = sorted(glob.glob(profile + "/**/*rank0*.xplane.pb", recursive=True))[:1]
    data, _ = raw_to_tool_data.xspace_to_tool_data(pb, "trace_viewer", {})
    trace = json.loads(data) if isinstance(data, (str, bytes)) else data
    names = {}
    for e in trace["traceEvents"]:
        if e.get("ph") == "M" and e.get("name") in ("process_name", "thread_name"):
            names[
                (e.get("pid"), e.get("tid") if e["name"] == "thread_name" else None)
            ] = e["args"]["name"]
    ev = [
        (
            names.get((e["pid"], None), ""),
            names.get((e["pid"], e.get("tid")), ""),
            e["ts"],
            e["dur"],
            e["name"],
        )
        for e in trace["traceEvents"]
        if e.get("ph") == "X"
    ]
    return [e for e in ev if e[0].startswith("/device:TPU:0")]


def programs(ev, key, lo_ms, hi_ms):
    mods = sorted(
        (
            e
            for e in ev
            if e[1] == "XLA Modules"
            and key in e[4]
            and lo_ms * 1e3 < e[3] < hi_ms * 1e3
        ),
        key=lambda e: e[2],
    )
    ops = sorted((e for e in ev if e[1] == "XLA Ops"), key=lambda e: e[2])
    starts = [o[2] for o in ops]
    for m in mods:
        i, j = bisect.bisect_left(starts, m[2]), bisect.bisect_left(starts, m[2] + m[3])
        yield m, ops[i:j]


def families(profile, key, lo_ms, hi_ms):
    """Median device time per kernel family over the program's instances; `conditional`
    wraps the DSA verify attention and is left out."""
    rows = []
    for m, ops in programs(device_events(profile), key, lo_ms, hi_ms):
        fam = collections.Counter()
        for o in ops:
            if not o[4].startswith("conditional"):
                fam[family(o[4])] += o[3]
        fam["Idle"] = m[3] - sum(fam.values())
        rows.append((m[3], fam))
    keys = [f for f, _ in FAMILIES] + ["Other", "Idle"]
    return {
        "instances": len(rows),
        "median_ms": round(statistics.median(r[0] for r in rows) / 1e3, 3),
        "families_ms": {
            k: round(statistics.median(r[1].get(k, 0) for r in rows) / 1e3, 3)
            for k in keys
        },
    }


def trace_excerpt(profile, key, lo_ms, hi_ms, window_us):
    """One steady forward of the profile: its whole run as (start, duration, family)
    pieces, and every TensorCore and SparseCore event of its first `window_us`."""
    ev = device_events(profile)
    progs = sorted(programs(ev, key, lo_ms, hi_ms), key=lambda p: p[0][3])
    m, ops = progs[len(progs) // 2]  # the instance of median duration
    t0 = m[2]
    strip = []
    for o in ops:
        if o[4].startswith("conditional") or o[3] < 0.05:
            continue
        fam = family(o[4])
        if (
            strip
            and strip[-1][2] == fam
            and o[2] - t0 - strip[-1][0] - strip[-1][1] < 2
        ):
            strip[-1][1] = round(o[2] + o[3] - t0 - strip[-1][0], 1)
        else:
            strip.append([round(o[2] - t0, 1), round(o[3], 1), fam])
    tc = [
        [
            round(o[2] - t0, 1),
            round(o[3], 1),
            o[4].split(".")[0] + (".call-done" if ".call-done" in o[4] else ""),
        ]
        for o in ops
        if o[2] - t0 < window_us
        and (o[3] >= 1.0 or "call-" in o[4])
        and not o[4].startswith("conditional")
    ]
    sc = [
        [
            e[0].rsplit(" ", 2)[-2] + " " + e[0].rsplit(" ", 1)[-1],
            e[1],
            round(e[2] - t0, 1),
            round(e[3], 1),
            e[4].split(".")[0],
        ]
        for e in ev
        if "SparseCore" in e[0]
        and e[1] in ("Sparse Core Ops", "TEC 0")
        and 0 <= e[2] - t0 < window_us
        and e[3] > 0
    ]
    return {
        "forward_ms": round(m[3] / 1e3, 2),
        "strip": strip,
        "tensorcore": tc,
        "sparsecore": sc,
    }


runs = f"{KIT}/dfx/runs"
if os.path.isdir(runs):
    out["profiles"] = {
        "c96, before split streams (32d15cb5)": families(
            f"{runs}/PFA/prof/c96/balanced", "custom_kernel", 30, 60
        ),
        "c96, split streams (4b1e5712)": families(
            f"{runs}/PFS96/prof/c96/balanced", "custom_kernel", 30, 60
        ),
        "c96, routing before the gather (c9146ac9)": families(
            f"{runs}/RRP/prof/c96/balanced", "custom_kernel", 30, 60
        ),
        "c96, final (b2890a2e)": families(
            f"{runs}/RPT/prof/c96/balanced", "custom_kernel", 25, 60
        ),
    }
    out["drafter_c96"] = families(
        f"{runs}/RPT/prof/c96/balanced", "dfly_proposer", 1.5, 3
    )
    out["c1_target"] = families(
        f"{runs}/RPT1/prof/c1_1k/decode_only", "custom_kernel", 2, 9
    )
    # With the draft tree on, the one-request drafter program is the tree's.
    out["c1_drafter"] = families(
        f"{runs}/RPT1/prof/c1_1k/decode_only", "tree_branch_to_copy", 0.3, 2
    )
    out["trace_c96"] = trace_excerpt(
        f"{runs}/RPT/prof/c96/balanced", "custom_kernel", 25, 60, 1500
    )
write(out)
