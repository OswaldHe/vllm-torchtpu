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
"""Held-out prompt sets that no tuning has seen (dfx/tasks_holdout/).

Usage: python -I dfx/make_holdout.py   (from the kit directory)
- code:  HumanEval problems 100-163 (the tuning runs used 0-99).
- write: no_robots test "Generation" prompts 100-199 (tuning used 0-99).
- warm:  2 prompts per task for the client's warm-up, measured nowhere:
         no_robots test "Brainstorm" 0-1 (code/json/write alike).
- codex: no_robots train "Coding" prompts 0-99 (natural-language requests,
         unlike HumanEval's echo of a given function).
- jsonx: no_robots train "Extract" prompts 0-99 answered as one JSON object
         (json-mode-eval's 100 prompts were all used in tuning; this set was
         fixed before any run on it).
"""

import json
import os

import pandas as pd

KIT = os.environ.get("HY4_KIT") or os.path.abspath(
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
)

D = f"{KIT}/data"
OUT = f"{KIT}/dfx/tasks_holdout"


def dump(name, rows, start):
    with open(os.path.join(OUT, f"{name}.jsonl"), "w") as f:
        for i, msgs in enumerate(rows):
            f.write(json.dumps({"id": f"{name}-{start + i}", "messages": msgs}) + "\n")
    print(name, len(rows))


os.makedirs(OUT, exist_ok=True)
h = pd.read_parquet(
    f"{D}/openai__openai_humaneval/openai_humaneval/test-00000-of-00001.parquet"
)
dump(
    "code",
    [
        [
            {
                "role": "user",
                "content": "Complete the following Python function. Reply with the "
                "complete function in a single ```python code block.\n\n"
                "```python\n" + p + "```",
            }
        ]
        for p in h["prompt"][100:]
    ],
    100,
)
n = pd.read_parquet(f"{D}/HuggingFaceH4__no_robots/data/test-00000-of-00001.parquet")
g = n[n.category == "Generation"].iloc[100:200]
dump("write", [[{"role": "user", "content": p}] for p in g["prompt"]], 100)
b = n[n.category == "Brainstorm"].head(2)
dump("warm", [[{"role": "user", "content": p}] for p in b["prompt"]], 0)

t = pd.read_parquet(f"{D}/HuggingFaceH4__no_robots/data/train-00000-of-00001.parquet")
ex = t[t.category == "Extract"].head(100)
dump(
    "jsonx",
    [
        [
            {
                "role": "system",
                "content": "You are a helpful assistant that answers in JSON. Reply "
                "with a single JSON object that holds the answer, and nothing else.",
            },
            {"role": "user", "content": p},
        ]
        for p in ex.prompt
    ],
    0,
)
cx = t[t.category == "Coding"].head(100)
dump("codex", [[{"role": "user", "content": p}] for p in cx.prompt], 0)
