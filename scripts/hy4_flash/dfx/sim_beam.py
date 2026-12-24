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
"""Latest-occurrence continuation vs a beam search over the memory's n-gram
counts, on a run's c1 streams (own text only). At each step's anchor (and
cuts j <= the run's accepted drafts), the latest-occurrence rule takes the
continuation after the latest end of the longest suffix; the beam search
grows B paths token by token, each next token scored by its count after the
longest suffix (of the path so far, 2..8 tokens) that occurred before,
backing off to shorter ones, and keeps the B most probable paths; the best
path is proposed. Reports tokens right per step (best cut) for both.
Usage: sim_beam.py TAG B"""
import collections, json, math, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from simlib import index_add, lookup, right, K, MIN_N, MAX_N
TAG, B = sys.argv[1], int(sys.argv[2])
CUTS = (0, 3, 5, 7)

def add_counts(counts, seq, start, end):
    # counts[ngram] -> Counter of next tokens, for n-grams ending before end.
    for e in range(start, end):
        nxt = seq[e + 1] if e + 1 < len(seq) else None
        if nxt is None: continue
        for n in range(MIN_N, MAX_N + 1):
            if e - n + 1 < 0: break
            counts[tuple(seq[e - n + 1:e + 1])][nxt] += 1

def beam(counts, prefix, length):
    paths = [(0.0, [])]
    for _ in range(length):
        new = []
        for score, path in paths:
            ctx = prefix + path
            for n in range(MAX_N, MIN_N - 1, -1):
                c = counts.get(tuple(ctx[-n:])) if len(ctx) >= n else None
                if c:
                    total = sum(c.values())
                    for tok, k in c.most_common(B):
                        new.append((score + math.log(k / total), path + [tok]))
                    break
        if not new: break
        new.sort(key=lambda x: -x[0]); paths = new[:B]
    return paths[0][1] if paths and paths[0][1] else []

for task in ("code", "json"):
    recs = [json.loads(l) for l in open(f"out/{TAG}c1_{task}.jsonl")]
    tot_l = tot_b = steps = 0
    for r in recs[:50]:
        seq = r["prompt_ids"] + [t for _, ids in r["chunks"] for t in ids]
        own, counts, done = {}, collections.defaultdict(collections.Counter), 0
        pos = len(r["prompt_ids"]) + len(r["chunks"][0][1])
        for _, ids in r["chunks"][1:]:
            a, acc = pos - 1, len(ids) - 1
            index_add(own, seq, done, a); add_counts(counts, seq, max(done - 1, 0), a); done = a
            bl = bb = 0
            for j in CUTS:
                if j > acc or a + j >= len(seq): continue
                truth = seq[a + j + 1:]
                idx = own if j == 0 else dict(own)
                if j: index_add(idx, seq, a, a + j)
                n, cont = lookup(idx, seq, a + j)
                if n: bl = max(bl, j + right(cont[:K - j], truth))
                path = beam(counts, seq[:a + j + 1], K - j)
                if path: bb = max(bb, j + right(path, truth))
            tot_l += bl; tot_b += bb; steps += 1
            pos += len(ids)
    print(task, f"B={B} tokens right per step: latest {tot_l / steps:.3f}, beam {tot_b / steps:.3f}")
