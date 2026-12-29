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
"""Agentic replay: Claude Code sessions from SemiAnalysis's Weka traces
(semianalysisai/cc-traces-weka-062126) against a vLLM server, closed loop.

Each trace's main agent stream (requests of type "s", in order) is one
session. A request's prompt is its hash blocks in order, each block 64 token
ids from the pool (agentic_pool.py) at an offset set by the trace id and the
block's hash id, so turns of a session share the prefixes the trace records
and sessions share nothing. It asks for the recorded output length with
ignore_eos and greedy sampling, through /v1/completions with token-id
prompts (no chat template). Subagent requests aren't replayed.

Sweep mode (default): `--concurrency` lanes. A lane takes the next session of
a seeded shuffle of the sessions whose main-stream peak (input + output)
fits `--max-context`, starts it at a seeded turn between 25 % and 75 % of its
turns, sends its turns back to back (no think time), then takes the next
session. No new request starts after `--duration` seconds; the run ends when
the last one finishes. With `--reset-cache` it first resets the server's
prefix cache and its KV connector's store (the server needs
VLLM_SERVER_DEV_MODE=1).

`--warm-start N` gives the first N sessions of that order the history a
server that had served them from their start would hold: before the
measured window, it sends the part of each one's start turn that an earlier
turn already held, through that turn's reply (one output token each, 16 at a
time, the session needed last first), then empties the device prefix cache.
A first turn then finds its history in the KV connector's host store and
prefills only its new tokens (tool results, the user's message). The
warm-up requests don't count in the results.

`--own-replies` puts the reply the server generated for a turn into the
next turn's prompt, in place of the recorded reply's blocks, so the server's
cache covers it, as it would for a real client. The rest of the prompt and
its length stay as recorded.

Check mode (`--check-sessions K --check-turns T`): one request at a time,
turns T of the first K sessions by trace id from their 25 % point, up to
`--check-max-tokens` each; saves every request's output token ids, so two
servers' runs can be compared (`--compare A B`). `--check-evict` empties the
device prefix cache before each request after the first, so a server with a
KV offload connector loads each history from its host store.
`--check-copies N` sends N identical copies of each request at once (the
first copy's output is kept), to compare batched with lone outputs.

Usage:
  python3 agentic_replay.py --traces traces.jsonl --pool pool.u32 \
      --concurrency 4 --duration 900 --out result.json
  python3 agentic_replay.py --compare off.json on.json
"""

import argparse
import array
import hashlib
import http.client
import json
import random
import statistics
import sys
import threading
import time
import urllib.parse
import urllib.request

BLOCK = 64
METRICS = (
    "vllm:prefix_cache_queries_total",
    "vllm:prefix_cache_hits_total",
    "vllm:spec_decode_num_drafts_total",
    "vllm:spec_decode_num_accepted_tokens_total",
    "vllm:prompt_tokens_total",
    "vllm:generation_tokens_total",
    "vllm:num_preemptions_total",
    "vllm:external_prefix_cache_queries_total",
    "vllm:external_prefix_cache_hits_total",
)


def load_sessions(path, max_context):
    sessions = []
    with open(path) as f:
        for line in f:
            t = json.loads(line)
            turns = [
                (r["hash_ids"], r["out"]) for r in t["requests"] if r.get("type") == "s"
            ]
            if turns and max(len(h) * BLOCK + o for h, o in turns) <= max_context:
                sessions.append((t["id"], turns))
    sessions.sort()
    return sessions


class Pool:
    def __init__(self, path):
        self.ids = array.array("I")
        with open(path, "rb") as f:
            self.ids.frombytes(f.read())
        if sys.byteorder != "little":
            self.ids.byteswap()
        self.cache = {}

    def prompt(self, trace, hash_ids, round_=0):
        """The token ids of `hash_ids`; `round_` > 0 (a later pass through
        the sessions) draws other tokens, so a repeated session shares no
        prefix with its earlier pass."""
        out = []
        for h in hash_ids:
            key = (trace, h, round_)
            block = self.cache.get(key)
            if block is None:
                name = f"{trace}:{h}" if round_ == 0 else f"{trace}:{round_}:{h}"
                digest = hashlib.sha256(name.encode()).digest()
                at = int.from_bytes(digest[:8], "little") % (len(self.ids) - BLOCK)
                block = self.cache[key] = self.ids[at : at + BLOCK].tolist()
            out.extend(block)
        return out


def scrape(base):
    text = urllib.request.urlopen(base + "/metrics", timeout=30).read().decode()
    vals = dict.fromkeys(METRICS, 0.0)
    for line in text.splitlines():
        for m in METRICS:
            if line.startswith(m + "{") or line.startswith(m + " "):
                vals[m] += float(line.rsplit(" ", 1)[1])
    return vals


def stream(base, model, prompt, max_tokens, log, meta, want_ids=False):
    """One streaming completion; returns the record of its timings."""
    body = {
        "model": model,
        "prompt": prompt,
        "max_tokens": max_tokens,
        "temperature": 0,
        "ignore_eos": True,
        "stream": True,
        "stream_options": {"include_usage": True, "continuous_usage_stats": True},
    }
    if want_ids:
        body["return_token_ids"] = True
    logged = dict(
        body,
        prompt={
            "tokens": len(prompt),
            "sha256": hashlib.sha256(json.dumps(prompt).encode()).hexdigest(),
        },
    )
    log.write(json.dumps({"event": "request", **meta, "body": logged}) + "\n")
    url = urllib.parse.urlparse(base)
    conn = http.client.HTTPConnection(url.hostname, url.port, timeout=3600)
    data = json.dumps(body)
    t0 = time.perf_counter()
    conn.request("POST", "/v1/completions", data, {"Content-Type": "application/json"})
    resp = conn.getresponse()
    rec = dict(
        meta,
        input_tokens=len(prompt),
        max_tokens=max_tokens,
        start=t0,
        status=resp.status,
    )
    if resp.status != 200:
        rec.update(error=resp.read().decode()[:2000], end=time.perf_counter())
        conn.close()
        return rec
    ttft, usage, ids = None, None, []
    for raw in resp:
        line = raw.decode().strip()
        if not line.startswith("data: ") or line == "data: [DONE]":
            continue
        msg = json.loads(line[6:])
        for ch in msg.get("choices") or []:
            if ttft is None and (ch.get("text") or ch.get("token_ids")):
                ttft = time.perf_counter() - t0
            ids.extend(ch.get("token_ids") or [])
        if msg.get("usage"):
            usage = msg["usage"]
    end = time.perf_counter()
    conn.close()
    out = usage["completion_tokens"] if usage else 0
    details = (usage or {}).get("prompt_tokens_details") or {}
    rec.update(
        end=end,
        ttft=ttft,
        output_tokens=out,
        e2e=end - t0,
        tpot=(end - t0 - ttft) / (out - 1) if out > 1 and ttft else None,
        cached_tokens=details.get("cached_tokens"),
    )
    if want_ids:
        rec["token_ids"] = ids
    log.write(
        json.dumps(
            {"event": "response", **{k: v for k, v in rec.items() if k != "token_ids"}}
        )
        + "\n"
    )
    return rec


def pct(xs, q):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(q * len(xs)))] if xs else None


def summarize(args, recs, before, after, wall):
    ok = [r for r in recs if r.get("status") == 200 and r.get("output_tokens")]
    first = min(r["start"] for r in recs)
    duration = max(r["end"] for r in recs) - first
    ttfts = [r["ttft"] * 1000 for r in ok if r["ttft"] is not None]
    tpots = [r["tpot"] * 1000 for r in ok if r["tpot"] is not None]
    inp = sum(r["input_tokens"] for r in ok)
    outp = sum(r["output_tokens"] for r in ok)
    d = {k: after[k] - before[k] for k in METRICS}
    drafts = d["vllm:spec_decode_num_drafts_total"]
    return {
        "concurrency": args.concurrency,
        "duration_s": duration,
        "issue_window_s": args.duration,
        "wall_s": wall,
        "completed": len(ok),
        "failed": len(recs) - len(ok),
        "total_input_tokens": inp,
        "total_output_tokens": outp,
        "mean_input_tokens": inp / max(1, len(ok)),
        "mean_output_tokens": outp / max(1, len(ok)),
        "output_throughput": outp / duration,
        "total_token_throughput": (inp + outp) / duration,
        "median_ttft_ms": statistics.median(ttfts) if ttfts else None,
        "p90_ttft_ms": pct(ttfts, 0.9),
        "median_tpot_ms": statistics.median(tpots) if tpots else None,
        "p90_tpot_ms": pct(tpots, 0.9),
        "prefix_cache_hit_rate": (
            d["vllm:prefix_cache_hits_total"] / d["vllm:prefix_cache_queries_total"]
            if d["vllm:prefix_cache_queries_total"]
            else 0.0
        ),
        # Hits a KV connector (host offload) served, as a share of the input tokens.
        "external_hit_rate": (
            d["vllm:external_prefix_cache_hits_total"] / inp if inp else 0.0
        ),
        "spec_decode_acceptance_length": (
            1 + d["vllm:spec_decode_num_accepted_tokens_total"] / drafts
            if drafts
            else None
        ),
        "server_prompt_tokens": d["vllm:prompt_tokens_total"],
        "server_generation_tokens": d["vllm:generation_tokens_total"],
        "preemptions": d["vllm:num_preemptions_total"],
        "sessions_started": args.sessions_started,
        "max_context": args.max_context,
        "seed": args.seed,
        "warm_start": getattr(args, "warm_start", 0),
        "own_replies": getattr(args, "own_replies", False),
        "warm_new_tokens": getattr(args, "warm_new_tokens", 0),
        # Sessions' first turns: those past the warmed sessions, and warmed
        # ones with at least 2,048 stored tokens that found less than half of
        # them (the KV connector's store evicted them).
        "first_turns": len([r for r in ok if "warm_held" in r]),
        "first_turns_unwarmed": sum(
            1
            for r in ok
            if "warm_held" in r and r["session"] >= getattr(args, "warm_start", 0)
        ),
        "first_turns_missed": sum(
            1
            for r in ok
            if r.get("warm_held", 0) >= 2048
            and (r["cached_tokens"] or 0) < r["warm_held"] // 2
        ),
    }


def common_blocks(a, b):
    """How many leading hash blocks `a` and `b` share."""
    n = 0
    for x, y in zip(a, b):
        if x != y:
            break
        n += 1
    return n


def warm_prompt(pool, trace, turns, start, round_=0):
    """The part of turn `start`'s prompt that the session's earlier turns
    held: through the reply of the latest turn it extends, or the blocks it
    shares with an earlier turn; None when that is under one block."""
    hash_ids = turns[start][0]
    best_c, best_j = 0, -1
    for j in range(start):
        c = common_blocks(turns[j][0], hash_ids)
        if c and c >= best_c:
            best_c, best_j = c, j
    if best_j < 0:
        return None
    prompt = pool.prompt(trace, hash_ids, round_)
    held, out = turns[best_j]
    if best_c >= len(held) - 1:
        n = min(len(prompt), len(held) * BLOCK + out)
    else:
        n = best_c * BLOCK
    return prompt[:n] if n >= BLOCK else None


def own_reply_prompt(recorded, hash_ids, sent):
    """`recorded` (the turn's prompt from the pool) with the server's replies
    in place of the recorded ones: it continues the sent turn it shares the
    most blocks with (`sent`: `(hash_ids, prompt, reply)`), after that turn's
    reply if it extends it."""
    best = None
    for held, prompt, reply in reversed(sent):
        c = common_blocks(held, hash_ids)
        if c and (best is None or c > best[0]):
            best = (c, held, prompt, reply)
    if best is None:
        return recorded
    c, held, prompt, reply = best
    if c >= len(held) - 1:
        head = prompt + reply
        return (
            head[: len(recorded)]
            if len(head) >= len(recorded)
            else head + recorded[len(head) :]
        )
    return prompt[: c * BLOCK] + recorded[c * BLOCK :]


def plan(args, sessions, count):
    """The first `count` sessions the lanes take, in order: `(trace, turns,
    start turn, pass)`. The seeded shuffle and the start draws come in the
    order the lanes took them before this was precomputed, so runs stay
    comparable; `pass` counts the times the lanes went through the sessions."""
    rng = random.Random(args.seed)
    order = list(range(len(sessions)))
    rng.shuffle(order)
    out = []
    for i in range(count):
        trace, turns = sessions[order[i % len(order)]]
        out.append(
            (trace, turns, int(len(turns) * rng.uniform(0.25, 0.75)), i // len(order))
        )
    return out


def warm(args, sessions, pool, log):
    """Store each of the first `--warm-start` sessions' history (`plan`): its
    turn before the start turn, one output token each; then empty the device
    prefix cache."""
    # Last needed first, so the store's oldest entries are the ones needed last.
    todo = [
        (trace, turns, start, round_)
        for trace, turns, start, round_ in plan(args, sessions, args.warm_start)
        if start > 0
    ][::-1]
    lock, nxt, done = threading.Lock(), [0], [0, 0]
    t0 = time.perf_counter()

    def worker():
        while True:
            with lock:
                if nxt[0] >= len(todo):
                    return
                trace, turns, start, round_ = todo[nxt[0]]
                nxt[0] += 1
            prompt = warm_prompt(pool, trace, turns, start, round_)
            if prompt is None:
                continue
            rec = stream(
                args.url,
                args.model,
                prompt,
                1,
                log,
                {"warm": True, "trace": trace, "turn": start},
            )
            if rec.get("status") != 200:
                raise RuntimeError(f"warm-up request failed: {rec.get('error')}")
            with lock:
                done[0] += 1
                done[1] += len(prompt) - (rec.get("cached_tokens") or 0)

    threads = [threading.Thread(target=worker) for _ in range(16)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    args.warm_new_tokens = done[1]
    print(
        f"warmed {done[0]} histories ({done[1]:,} new tokens) in "
        f"{time.perf_counter() - t0:.0f} s",
        flush=True,
    )
    time.sleep(10)
    reset(args.url, external=False)
    print("emptied the device prefix cache", flush=True)


def sweep(args, sessions, pool, log):
    starts = plan(args, sessions, 100_000)
    lock, recs, nxt = threading.Lock(), [], [0]
    args.sessions_started = 0
    stop_at = time.perf_counter() + args.duration

    def lane(i):
        while time.perf_counter() < stop_at:
            with lock:
                session = nxt[0]
                trace, turns, start, round_ = starts[session]
                nxt[0] += 1
                args.sessions_started += 1
            # The history the warm-up stored for this session's first turn.
            held = (
                warm_prompt(pool, trace, turns, start, round_) or []
                if session < args.warm_start
                else []
            )
            sent = []
            for k in range(start, len(turns)):
                if time.perf_counter() >= stop_at:
                    return
                hash_ids, out = turns[k]
                prompt = pool.prompt(trace, hash_ids, round_)
                if args.own_replies:
                    prompt = own_reply_prompt(prompt, hash_ids, sent)
                max_tokens = max(1, min(out, args.max_context - len(prompt)))
                meta = {"lane": i, "trace": trace, "turn": k, "pass": round_}
                if k == start:
                    meta.update(session=session, warm_held=len(held))
                rec = stream(
                    args.url,
                    args.model,
                    prompt,
                    max_tokens,
                    log,
                    meta,
                    want_ids=args.own_replies,
                )
                reply = rec.pop("token_ids", None) or []
                if args.own_replies:
                    # The last few turns: a side request's next turn continues
                    # the turn before it.
                    sent = (sent + [(hash_ids, prompt, reply)])[-4:]
                with lock:
                    recs.append(rec)

    before, t0 = scrape(args.url), time.perf_counter()
    threads = [
        threading.Thread(target=lane, args=(i,)) for i in range(args.concurrency)
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    return recs, before, scrape(args.url), time.perf_counter() - t0


def reset(base, external):
    """Empty the server's prefix cache (and, with `external`, the KV connector's
    store); retries while blocks are still held. A connector whose store can't
    be reset (the Raiden offload store) keeps it: then only the device cache is
    reset, and a run that needs an empty store starts a new server."""
    for attempt in range(60):
        ext = external and attempt < 3
        url = f"{base}/reset_prefix_cache?reset_external={'true' if ext else 'false'}"
        req = urllib.request.Request(url, method="POST")
        body = urllib.request.urlopen(req, timeout=60).read().decode()
        if '"success":false' not in body.replace(" ", ""):
            if external and not ext:
                print(
                    "the connector's store can't be reset: reset the device cache only",
                    flush=True,
                )
            return
        time.sleep(1)
    raise RuntimeError(f"reset_prefix_cache kept failing: {body}")


def check(args, sessions, pool, log):
    recs = []
    before, t0 = scrape(args.url), time.perf_counter()
    for trace, turns in sessions[: args.check_sessions]:
        start = len(turns) // 4
        for k in range(start, min(len(turns), start + args.check_turns)):
            if args.check_evict and recs:
                reset(args.url, external=False)
            prompt = pool.prompt(trace, turns[k][0])
            meta = {"trace": trace, "turn": k}
            if args.check_copies > 1:
                # Identical copies at once, so the server batches them.
                copies = [None] * args.check_copies

                def send(i, prompt=prompt, meta=meta, copies=copies):
                    copies[i] = stream(
                        args.url,
                        args.model,
                        prompt,
                        args.check_max_tokens,
                        log,
                        meta,
                        want_ids=True,
                    )

                threads = [
                    threading.Thread(target=send, args=(i,)) for i in range(len(copies))
                ]
                for t in threads:
                    t.start()
                for t in threads:
                    t.join()
                rec = copies[0]
                rec["copies_agree"] = all(
                    c.get("token_ids") == rec.get("token_ids") for c in copies
                )
            else:
                rec = stream(
                    args.url,
                    args.model,
                    prompt,
                    args.check_max_tokens,
                    log,
                    meta,
                    want_ids=True,
                )
            recs.append(rec)
            print(
                f"{trace[:8]} turn {k}: {len(prompt)} in, "
                f"cached {rec.get('cached_tokens')}, "
                f"ttft {rec.get('ttft') or 0:.3f} s",
                flush=True,
            )
    return recs, before, scrape(args.url), time.perf_counter() - t0


def compare(a_path, b_path):
    with open(a_path) as f:
        a = json.load(f)["requests"]
    with open(b_path) as f:
        b = json.load(f)["requests"]
    same = 0
    for x, y in zip(a, b):
        assert (x["trace"], x["turn"]) == (y["trace"], y["turn"])
        xi, yi = x["token_ids"], y["token_ids"]
        diff = next((i for i, (p, q) in enumerate(zip(xi, yi)) if p != q), None)
        if diff is None and len(xi) == len(yi):
            same += 1
        print(
            f"{x['trace'][:8]} turn {x['turn']}: cached {x.get('cached_tokens')} vs "
            f"{y.get('cached_tokens')}, "
            + (
                "identical"
                if diff is None and len(xi) == len(yi)
                else f"first difference at token {diff}"
            )
        )
    print(f"{same} of {len(a)} outputs identical")
    return same == len(a)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--traces")
    ap.add_argument("--pool")
    ap.add_argument("--url", default="http://127.0.0.1:8000")
    ap.add_argument("--model", default="tencent/Hy4-flash-FP8")
    ap.add_argument("--max-context", type=int, default=131072)
    ap.add_argument("--concurrency", type=int, default=1)
    ap.add_argument("--duration", type=float, default=900)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--reset-cache", action="store_true")
    ap.add_argument("--warm-start", type=int, default=0)
    ap.add_argument("--own-replies", action="store_true")
    ap.add_argument("--check-sessions", type=int, default=0)
    ap.add_argument("--check-turns", type=int, default=8)
    ap.add_argument("--check-max-tokens", type=int, default=128)
    ap.add_argument("--check-evict", action="store_true")
    ap.add_argument("--check-copies", type=int, default=1)
    ap.add_argument("--compare", nargs=2)
    ap.add_argument("--out")
    args = ap.parse_args()
    if args.compare:
        sys.exit(0 if compare(*args.compare) else 1)
    sessions = load_sessions(args.traces, args.max_context)
    print(f"{len(sessions)} sessions fit {args.max_context} tokens", flush=True)
    pool = Pool(args.pool)
    if args.reset_cache:
        reset(args.url, external=True)
        print("reset the prefix cache and the connector's store", flush=True)
    with open(args.out + ".log.jsonl", "w") as log:
        if args.check_sessions:
            args.sessions_started = args.check_sessions
            recs, before, after, wall = check(args, sessions, pool, log)
        else:
            if args.warm_start:
                warm(args, sessions, pool, log)
            recs, before, after, wall = sweep(args, sessions, pool, log)
    result = summarize(args, recs, before, after, wall)
    print(json.dumps(result, indent=1))
    with open(args.out, "w") as f:
        json.dump(dict(result, requests=recs), f)


main()
