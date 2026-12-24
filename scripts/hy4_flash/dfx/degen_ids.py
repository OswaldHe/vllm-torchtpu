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
"""Per task: outputs identical, and for differing ones the distinct token 4-gram ratio (NEW minus BASE): a loop
drops it far below the base's. Usage: degen_ids.py BASE NEW CONC TASKS"""
import json, sys

def load(tag, conc, task):
    out = {}
    for line in open(f"out/{tag}{conc}_{task}.jsonl"):
        r = json.loads(line)
        out[r["id"]] = [t for _, ids in r["chunks"] for t in ids]
    return out

def ratio(ids):
    g = [tuple(ids[i:i + 4]) for i in range(len(ids) - 3)]
    return len(set(g)) / len(g) if g else 1.0

base, new, conc, tasks = sys.argv[1:5]
for task in tasks.split(","):
    b, n = load(base, conc, task), load(new, conc, task)
    ids = [i for i in b if i in n]
    diff = [i for i in ids if b[i] != n[i]]
    d = sorted(ratio(n[i]) - ratio(b[i]) for i in diff)
    lo = f"{d[0]:+.3f}" if d else "-"
    print(f"{task:8s} {conc} identical {len(ids) - len(diff)}/{len(ids)}  differing: worst ratio change {lo}, "
          f"mean {sum(d) / len(d) if d else 0:+.4f}")
