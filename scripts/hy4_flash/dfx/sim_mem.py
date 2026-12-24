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
"""Offline estimate of suffix-memory drafts against the served drafter (dfx).

Usage: python -I dfx/sim_mem.py dfx/out/TAG_TASK.jsonl [...]

Each trace line holds a request's prompt ids and its streamed chunks; with
DFly at greedy, chunk i >= 1 is one verify step that accepted len - 1 drafts.
At every step boundary this replays what a token memory would have proposed:
the continuation after the most recent earlier occurrence of the longest
suffix (n >= NMIN tokens) of the context, searched in
- "req": the request's own prompt and output so far;
- "glob": that plus every earlier request's prompt and output in the file.
It reports, per boundary, the drafter's accepted count `a` (observed) and the
memory's correct prefix length `m` (exact, from the known greedy output), and
estimates acceptance length (tokens per step) for simple policies on the
observed step boundaries.
"""

import json
import sys
from collections import defaultdict

import numpy as np

NMIN = 2
NMAX = 8
K = 5


class SuffixIndex:
    """Hash of every n-gram (n = NMIN..NMAX) -> end position of its most
    recent occurrence, over an append-only token list."""

    def __init__(self):
        self.toks = []
        self.last = [dict() for _ in range(NMAX + 1)]

    def extend(self, ids):
        for t in ids:
            self.toks.append(t)
            i = len(self.toks)
            for n in range(NMIN, NMAX + 1):
                if i - n < 0:
                    break
                key = tuple(self.toks[i - n:i])
                # Stored after lookup use: a position whose continuation exists.
                self.last[n][key] = i

    def propose(self, context, length):
        """(match n, continuation) for the longest suffix of `context` seen
        before in the index, excluding the context's own end."""
        for n in range(min(NMAX, len(context)), NMIN - 1, -1):
            key = tuple(context[-n:])
            end = self.last[n].get(key)
            if end is None:
                continue
            cont = self.toks[end:end + length]
            if cont:
                return n, cont
        return 0, []


def correct_prefix(prop, truth):
    m = 0
    for p, t in zip(prop, truth):
        if p != t:
            break
        m += 1
    return m


def main():
    rows = defaultdict(list)  # (scope) -> list of (a, n, m) per boundary
    for path in sys.argv[1:]:
        glob = SuffixIndex()
        for line in open(path):
            r = json.loads(line)
            out = [t for _, ids in r["chunks"] for t in ids]
            if len(r["chunks"]) < 2:
                glob.extend(r["prompt_ids"] + out)
                continue
            req = SuffixIndex()
            # Index everything but the newest token: a proposal follows an
            # earlier occurrence, never the context's own end.
            ctx = list(r["prompt_ids"]) + list(r["chunks"][0][1])
            req.extend(ctx[:-1])
            gl_start = len(glob.toks)
            glob.extend(ctx[:-1])
            j = len(r["chunks"][0][1])
            for _, ids in r["chunks"][1:]:
                a = len(ids) - 1
                truth = out[j:j + 16]
                for scope, idx in (("req", req), ("glob", glob)):
                    n, prop = idx.propose(ctx, 16)
                    m = correct_prefix(prop, truth)
                    rows[scope].append((a, n, m, len(prop)))
                # Advance: index the tokens that are now not the newest.
                new = out[j:j + len(ids)]
                req.extend([ctx[-1]] + new[:-1])
                glob.extend([ctx[-1]] + new[:-1])
                ctx += new
                j += len(ids)
            req.extend([ctx[-1]])
            glob.extend([ctx[-1]])
            del gl_start
    for scope, v in rows.items():
        v = np.array(v)
        a, n, m, plen = v.T
        base = (a + 1).mean()
        print(f"\n[{scope}] steps {len(a)}  drafter acceptance length {base:.3f}  "
              f"memory has a proposal {np.mean(plen > 0):.1%}")
        for cap in (5, 15):
            mc = np.minimum(m, cap)
            print(f"  cap {cap:2d}: oracle max(a, m) {(np.maximum(a, mc) + 1).mean():.3f}  "
                  f"(+{(np.maximum(a, mc) + 1).mean() / base - 1:.1%}),  "
                  f"memory only {(mc + 1).mean():.3f}")
            for tau in (2, 3, 4, 5, 6, 8):
                use = n >= tau
                acc = np.where(use, mc, a)
                print(f"    use memory when match n >= {tau}: {(acc + 1).mean():.3f} "
                      f"(+{(acc + 1).mean() / base - 1:+.1%}), used {use.mean():.1%}, "
                      f"memory right on first {np.mean(mc[use] >= 1) if use.any() else 0:.1%}, "
                      f"mean m when used {mc[use].mean() if use.any() else 0:.2f} vs a {a[use].mean() if use.any() else 0:.2f}")


if __name__ == "__main__":
    main()
