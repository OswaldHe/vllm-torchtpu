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
"""Fresh confirmation sets (dfx/tasks_fresh/), fixed before any run on them.

Usage: python -I dfx/make_fresh.py   (from the kit directory)
- codex: no_robots train "Coding" prompts 100-199
- write: no_robots train "Generation" prompts 200-299
- jsonx: no_robots train "Extract" prompts 100-182, answered as one JSON object
- warm:  the held-out warm-up prompts (no_robots test Brainstorm 0-1)
"""

import json
import os
import shutil

import pandas as pd

KIT = os.environ.get("HY4_KIT") or os.path.abspath(
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
)

D = f"{KIT}/data"
OUT = f"{KIT}/dfx/tasks_fresh"
JSON_SYSTEM = (
    "You are a helpful assistant that answers in JSON. Reply with a single JSON "
    "object that holds the answer, and nothing else."
)


def dump(name, rows, start):
    with open(os.path.join(OUT, f"{name}.jsonl"), "w") as f:
        for i, msgs in enumerate(rows):
            f.write(json.dumps({"id": f"{name}-{start + i}", "messages": msgs}) + "\n")
    print(name, len(rows))


os.makedirs(OUT, exist_ok=True)
t = pd.read_parquet(f"{D}/HuggingFaceH4__no_robots/data/train-00000-of-00001.parquet")


def cat(c):
    return t[t.category == c].prompt.tolist()


dump("codex", [[{"role": "user", "content": p}] for p in cat("Coding")[100:200]], 100)
dump(
    "write", [[{"role": "user", "content": p}] for p in cat("Generation")[200:300]], 200
)
dump(
    "jsonx",
    [
        [{"role": "system", "content": JSON_SYSTEM}, {"role": "user", "content": p}]
        for p in cat("Extract")[100:183]
    ],
    100,
)
shutil.copy("dfx/tasks_holdout/warm.jsonl", os.path.join(OUT, "warm.jsonl"))
