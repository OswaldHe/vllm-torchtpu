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
"""Offline scoring of DFly route selection from a route dump (HY4_RDUMP).

Usage: route_sim.py DUMP.jsonl TAG   (from dfx/; TAG's c1 outputs in out/TAGc1_*.jsonl)

Each dumped step holds 1 + D chains of D drafts: chain 0 is the greedy chain,
chain c takes the drafter's second choice at position c and continues
greedily. A step is placed in its request by its anchor (the bonus token's
position), and each chain's accepted length is its leading agreement with the
request's greedy output after the anchor. Reported per task: the greedy
chain's mean accepted drafts, the oracle's (best chain), and selection rules
that pick one chain per step from the drafter's probabilities alone.
"""
import json
import os
import sys
from collections import defaultdict

import numpy as np

dump, tag = sys.argv[1], sys.argv[2]
recs = [json.loads(line) for line in open(dump)]
reqs = []
for task in os.environ.get("SIM_TASKS", "code,json,write").split(","):
    try:
        rows = [json.loads(line) for line in open(f"out/{tag}c1_{task}.jsonl")]
    except FileNotFoundError:
        continue
    rows.sort(key=lambda r: int(r["id"].split("-")[-1]))
    for r in rows:
        out = [t for _, ids in r["chunks"] for t in ids]
        reqs.append((task, r["prompt_ids"] + out, len(r["prompt_ids"])))

# Split the dump into runs of rising anchors, then match runs to requests in order.
runs, cur = [], []
for i, rec in enumerate(recs):
    if cur and rec["anchor"] <= recs[cur[-1]]["anchor"]:
        runs.append(cur)
        cur = []
    cur.append(i)
if cur:
    runs.append(cur)


def fits(req, run):
    full = req[1]
    # A request's first step anchors at its first output token.
    if recs[run[0]]["anchor"] != req[2]:
        return False
    ok = sum(1 for i in run if recs[i]["anchor"] < len(full) and full[recs[i]["anchor"]] == recs[i]["bonus"])
    return ok >= 0.6 * len(run)


place, pointer = {}, 0
for run in runs:
    for r in range(pointer, min(pointer + 40, len(reqs))):
        if fits(reqs[r], run):
            pointer = r
            for i in run:
                place[i] = r
            break
print(f"{len(recs)} steps, {len(runs)} runs, {len(place)} placed in {len(set(place.values()))} requests")


def accepted(chain, truth):
    n = 0
    for a, b in zip(chain, truth):
        if a != b:
            break
        n += 1
    return n


NB = 10
by_task = defaultdict(lambda: defaultdict(list))
# Prequential calibration: acceptance by (position, rank, prob bucket), learned from earlier steps.
cal = defaultdict(lambda: [1.0, 2.0])


def rate(pos, rank, p):
    hit, tot = cal[(pos, rank, min(NB - 1, int(p * NB)))]
    return hit / tot


for i in sorted(place):
    rec = recs[i]
    task, full, _ = reqs[place[i]]
    a = rec["anchor"]
    truth = full[a + 1 : a + 1 + len(rec["toks"][0])]
    if len(truth) < len(rec["toks"][0]):
        continue  # the request's last steps: truth cut short
    toks, probs = rec["toks"], rec["probs"]
    acc = [accepted(c, truth) for c in toks]
    d = len(toks[0])
    stats = by_task[task]
    stats["greedy"].append(acc[0])
    stats["oracle"].append(max(acc))
    stats["served"].append(accepted(rec["drafts"][:d], truth))

    def expected(c, q):
        s, run = 0.0, 1.0
        for j in range(d):
            run *= q(c, j)
            s += run
        return s

    raw = lambda c, j: probs[c][j]
    calq = lambda c, j: rate(j, int(c == j + 1), probs[c][j])
    for name, q in (("raw", raw), ("cal", calq)):
        best = max(range(len(toks)), key=lambda c: expected(c, q))
        stats[f"pick_{name}"].append(acc[best])
        stats[f"dev_{name}"].append(best != 0)
    # Learn from what this step's verify reveals: the greedy chain's positions
    # up to its first miss, and each deviation's own position if its prefix held.
    for j in range(min(d, acc[0] + 1)):
        e = cal[(j, 0, min(NB - 1, int(probs[0][j] * NB)))]
        e[0] += truth[j] == toks[0][j]
        e[1] += 1
    for c in range(1, len(toks)):
        j = c - 1
        if acc[0] >= j:  # prefix right: the deviation's token was checkable
            e = cal[(j, 1, min(NB - 1, int(probs[c][j] * NB)))]
            e[0] += truth[j] == toks[c][j]
            e[1] += 1

for task, s in by_task.items():
    g = np.mean(s["greedy"])
    print(f"{task}: steps {len(s['greedy'])}  served {np.mean(s['served']):.3f}  greedy {g:.3f}  "
          f"oracle {np.mean(s['oracle']):.3f} ({np.mean(s['oracle']) / g:.3f}x)  "
          f"pick_raw {np.mean(s['pick_raw']):.3f} (dev {np.mean(s['dev_raw']):.2f})  "
          f"pick_cal {np.mean(s['pick_cal']):.3f} (dev {np.mean(s['dev_cal']):.2f})")
