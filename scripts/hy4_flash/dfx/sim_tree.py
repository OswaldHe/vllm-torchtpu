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
"""Offline estimates on a run's c1 token streams (out/{TAG}c1_{task}.jsonl):
(a) splice: after a step that accepted all D drafter positions, the memory's
    continuation looked up at anchor + D (the drafter's last token) — how many
    more tokens it would have added past what the run accepted;
(b) a corpus memory over earlier requests (same task, last N tokens): steps
    where the request's own memory has no match but the corpus does, and how
    many tokens its continuation gets right.
Usage: sim_tree.py TAG [D]"""
import json, sys
TAG = sys.argv[1]; D = int(sys.argv[2]) if len(sys.argv) > 2 else 7
K, MIN_N, MAX_N, CORPUS = 13, 2, 8, 65536

def index_add(idx, seq, start, end):
    for e in range(start, end):
        for n in range(MIN_N, MAX_N + 1):
            if e - n + 1 < 0: break
            idx[tuple(seq[e - n + 1:e + 1])] = e  # latest end of each n-gram

def lookup(idx, seq, a, src=None):
    """Continuation after the latest earlier end of the longest suffix of
    seq ending at a (src: the sequence idx indexes; default seq)."""
    src = seq if src is None else src
    for n in range(MAX_N, MIN_N - 1, -1):
        if a - n + 1 < 0: continue
        e = idx.get(tuple(seq[a - n + 1:a + 1]))
        if e is not None and (src is not seq or e < a):
            return n, src[e + 1:e + 1 + K]
    return 0, []

def right(cont, truth):
    m = 0
    for x, y in zip(cont, truth):
        if x != y: break
        m += 1
    return m

for task in ("code", "json", "write"):
    recs = [json.loads(l) for l in open(f"out/{TAG}c1_{task}.jsonl")]
    recs.sort(key=lambda r: int(r["id"].split("-")[1]))
    corpus = []
    steps = full = 0; gain_splice = 0; corpus_steps = corpus_only = 0; corpus_right = 0; own_right = 0
    for r in recs:
        out = [t for _, ids in r["chunks"] for t in ids]
        seq = r["prompt_ids"] + out
        own = {}
        done = 0  # ends indexed in `own`: all before `done`
        cidx = {}
        index_add(cidx, corpus, 0, len(corpus))
        pos = len(r["prompt_ids"]) + len(r["chunks"][0][1])
        for _, ids in r["chunks"][1:]:
            a = pos - 1  # anchor: last committed token
            n_acc = len(ids)  # accepted drafts + bonus this step
            steps += 1
            truth = seq[a + 1:a + 1 + K + 1]
            index_add(own, seq, done, a); done = a  # ends before the anchor
            # (a) splice at anchor + D when the run accepted >= D positions
            if n_acc >= D + 1 and a + D < len(seq):
                full += 1
                idx2 = dict(own); index_add(idx2, seq, a, a + D)
                n, cont = lookup(idx2, seq, a + D)
                extra = right(cont[:K - D], seq[a + D + 1:])
                gain_splice += max(0, extra - (n_acc - 1 - D))
            # (b) corpus memory where the own memory has no match
            n_own, c_own = lookup(own, seq, a)
            own_right += right(c_own, truth) if n_own else 0
            n_c, c_c = lookup(cidx, seq, a, corpus)
            if n_c:
                corpus_steps += 1
                if not n_own:
                    corpus_only += 1
                    corpus_right += right(c_c, truth)
            pos += len(ids)
        corpus = (corpus + seq)[-CORPUS:]
    print(f"{task}: {steps} steps; splice: {full} steps accepted >= {D} positions, "
          f"+{gain_splice / steps:.3f} tokens/step; corpus: matches on {corpus_steps / steps:.0%} of steps, "
          f"{corpus_only / steps:.0%} where the own memory has none, those right for "
          f"{corpus_right / max(corpus_only, 1):.2f} tokens on average (+{corpus_right / steps:.3f}/step if all taken); "
          f"own memory right {own_right / steps:.2f} tokens/step")
