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
"""Streaming benchmark client for the standard tasks (dfx).

Usage (from the kit directory, server on :8000):
  python -I dfx/client.py TAG [--tasks code,json,write] [--n 100] [--conc 1]
                              [--max-tokens 512] [--temp 0] [--warmup 2]

Renders each task's messages with the server's chat template (no_think,
via /tokenize), sends token ids to /v1/completions with stream=true and
return_token_ids, and records every streamed chunk's arrival time and token
ids. With DFly each chunk after the first is one verify step: its size is the
step's accepted drafts + 1. Writes dfx/out/TAG_TASK.jsonl (per request) and
dfx/out/TAG_summary.json (per task: throughput, TTFT, TPOT, ITL, E2E latency,
tokens per step from the stream, and acceptance from the server counters).
"""

import argparse
import asyncio
import json
import os
import time
import urllib.request

import aiohttp
import numpy as np

KIT = os.environ.get("HY4_KIT") or os.path.abspath(
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
)

BASE = "http://localhost:8000"
MODEL = "tencent/Hy4-flash-FP8"
ROOT = f"{KIT}/dfx"


def counters():
    """(drafts, draft tokens, accepted, per-position accepted...) totals."""
    text = urllib.request.urlopen(BASE + "/metrics", timeout=10).read().decode()
    want = {
        "vllm:spec_decode_num_drafts_total{": [],
        "vllm:spec_decode_num_draft_tokens_total{": [],
        "vllm:spec_decode_num_accepted_tokens_total{": [],
        "vllm:spec_decode_num_accepted_tokens_per_pos_total{": [],
    }
    for line in text.splitlines():
        for k, v in want.items():
            if line.startswith(k):
                v.append(float(line.rsplit(" ", 1)[1]))
    out = [sum(want[k]) for k in list(want)[:3]] + want[list(want)[3]]
    return np.array(out)


def tokenize(messages):
    """The server's own chat-template rendering (no_think), as token ids."""
    body = json.dumps(
        {
            "model": MODEL,
            "messages": messages,
            "add_generation_prompt": True,
            "chat_template_kwargs": {"reasoning_effort": "no_think"},
        }
    ).encode()
    req = urllib.request.Request(
        BASE + "/tokenize", data=body, headers={"Content-Type": "application/json"}
    )
    return json.loads(urllib.request.urlopen(req, timeout=60).read())["tokens"]


def acceptance(before, after):
    d = after - before
    drafts, tokens, accepted = d[0], d[1], d[2]
    if drafts <= 0:
        return {}
    return {
        "drafts": int(drafts),
        "acceptance_length": 1 + accepted / drafts,
        "draft_acceptance": accepted / tokens,
        "per_position": [p / drafts for p in d[3:]],
    }


async def one(session, sem, rec, args):
    async with sem:
        body = {
            "model": MODEL,
            "prompt": rec["prompt_ids"],
            "max_tokens": args.max_tokens,
            "temperature": args.temp,
            "stream": True,
            "return_token_ids": True,
            "seed": 0,
        }
        t0 = time.perf_counter()
        chunks = []
        finish = None
        async with session.post(BASE + "/v1/completions", json=body) as resp:
            resp.raise_for_status()
            buf = b""
            async for data in resp.content.iter_any():
                buf += data
                while b"\n\n" in buf:
                    event, buf = buf.split(b"\n\n", 1)
                    for line in event.split(b"\n"):
                        if not line.startswith(b"data: "):
                            continue
                        payload = line[6:]
                        if payload == b"[DONE]":
                            continue
                        msg = json.loads(payload)
                        if not msg.get("choices"):
                            continue
                        ch = msg["choices"][0]
                        ids = ch.get("token_ids") or []
                        if ids:
                            chunks.append((time.perf_counter() - t0, ids))
                        if ch.get("finish_reason"):
                            finish = ch["finish_reason"]
        rec = dict(rec)
        rec["chunks"] = chunks
        rec["finish"] = finish
        rec["t_start"] = t0
        rec["t_end"] = time.perf_counter()
        return rec


def summarize(recs, duration):
    ttft, tpot, itl, e2e, steps = [], [], [], [], []
    out_tokens = 0
    for r in recs:
        ch = r["chunks"]
        if not ch:
            continue
        n = sum(len(ids) for _, ids in ch)
        out_tokens += n
        ttft.append(ch[0][0] * 1e3)
        e2e.append(ch[-1][0] * 1e3)
        if n > 1:
            tpot.append((ch[-1][0] - ch[0][0]) * 1e3 / (n - 1))
        times = [t for t, _ in ch]
        itl.extend(np.diff(times) * 1e3)
        steps.extend(len(ids) for _, ids in ch[1:])

    def stats(x):
        x = np.asarray(x, dtype=np.float64)
        if x.size == 0:
            return {}
        return {
            "mean": float(x.mean()),
            "median": float(np.median(x)),
            "p90": float(np.percentile(x, 90)),
            "p99": float(np.percentile(x, 99)),
        }

    return {
        "requests": len(recs),
        "duration_s": duration,
        "output_tokens": out_tokens,
        "output_tok_s": out_tokens / duration,
        "requests_s": len(recs) / duration,
        "ttft_ms": stats(ttft),
        "tpot_ms": stats(tpot),
        "itl_ms": stats(itl),
        "e2el_ms": stats(e2e),
        "tokens_per_step_stream": float(np.mean(steps)) if steps else None,
    }


async def run_task(task, recs, args, warm=None):
    sem = asyncio.Semaphore(args.conc)
    timeout = aiohttp.ClientTimeout(total=3600)
    async with aiohttp.ClientSession(timeout=timeout) as session:
        # The warm-up's prompts: its own (measured nowhere), or the first
        # measured ones, which a build remembering other requests then sees
        # again.
        warm = warm if warm is not None else recs[: args.warmup]
        if args.warmup and warm:
            await asyncio.gather(*(one(session, sem, r, args) for r in warm))
        before = counters()
        t0 = time.perf_counter()
        done = await asyncio.gather(*(one(session, sem, r, args) for r in recs))
        duration = time.perf_counter() - t0
        after = counters()
    s = summarize(done, duration)
    s.update(acceptance(before, after))
    return done, s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("tag")
    ap.add_argument("--tasks", default="code,json,write")
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--conc", type=int, default=1)
    ap.add_argument("--max-tokens", type=int, default=512)
    ap.add_argument("--temp", type=float, default=0.0)
    ap.add_argument("--warmup", type=int, default=2)
    ap.add_argument("--task-dir", default="tasks")
    ap.add_argument(
        "--warmup-file",
        default=None,
        help="a jsonl of warm-up prompts, measured nowhere",
    )
    args = ap.parse_args()
    os.makedirs(f"{ROOT}/out", exist_ok=True)
    summary = {"args": vars(args)}
    for task in args.tasks.split(","):
        recs = []
        with open(f"{ROOT}/{args.task_dir}/{task}.jsonl") as f:
            for line in list(f)[: args.n]:
                d = json.loads(line)
                recs.append(
                    {"id": d["id"], "task": task, "prompt_ids": tokenize(d["messages"])}
                )
        warm = None
        if args.warmup_file:
            with open(args.warmup_file) as f:
                warm = [
                    {
                        "id": f"warm-{i}",
                        "task": task,
                        "prompt_ids": tokenize(json.loads(line)["messages"]),
                    }
                    for i, line in enumerate(f)
                ][: args.warmup]
        done, s = asyncio.run(run_task(task, recs, args, warm))
        summary[task] = s
        with open(f"{ROOT}/out/{args.tag}_{task}.jsonl", "w") as f:
            for r in done:
                f.write(
                    json.dumps(
                        {
                            k: r[k]
                            for k in ("id", "task", "prompt_ids", "chunks", "finish")
                        }
                    )
                    + "\n"
                )
        print(
            f"{task:6} c{args.conc} out {s['output_tok_s']:8.1f} tok/s  "
            f"TTFT med {s['ttft_ms'].get('median', 0):7.1f}  "
            f"TPOT med {s['tpot_ms'].get('median', 0):6.2f}  "
            f"ITL med {s['itl_ms'].get('median', 0):6.2f}  "
            f"E2E med {s['e2el_ms'].get('median', 0):7.0f} ms  "
            f"accept {s.get('acceptance_length', float('nan')):.2f}  "
            f"stream {s['tokens_per_step_stream'] or 0:.2f}  "
            f"pos {' '.join(f'{p:.2f}' for p in s.get('per_position', []))}",
            flush=True,
        )
    with open(f"{ROOT}/out/{args.tag}_summary.json", "w") as f:
        json.dump(summary, f, indent=1)


if __name__ == "__main__":
    main()
