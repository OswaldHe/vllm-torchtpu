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
