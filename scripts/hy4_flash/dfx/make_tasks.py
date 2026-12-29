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
"""Build the standard-task prompt sets for the DFly speculation work (dfx).

Usage: python -I dfx/make_tasks.py   (from the kit directory)

Writes dfx/tasks/{code,json,write}.jsonl, one {"id", "messages"} per line:
- code:  HumanEval (164): complete the function, answer in one Python block.
- json:  NousResearch json-mode-eval (100): system prompt with a JSON schema,
         user text; answer is a JSON object.
- write: HuggingFaceH4 no_robots test split, category Generation (first 100):
         English writing (stories, poems, letters, posts).
"""

import json
import os

import pandas as pd

KIT = os.environ.get("HY4_KIT") or os.path.abspath(
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
)

D = f"{KIT}/data"
OUT = f"{KIT}/dfx/tasks"


def dump(name, rows):
    with open(os.path.join(OUT, f"{name}.jsonl"), "w") as f:
        for i, msgs in enumerate(rows):
            f.write(json.dumps({"id": f"{name}-{i}", "messages": msgs}) + "\n")
    print(name, len(rows))


def main():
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
                    "content": "Complete the following Python function. Reply with "
                    "the complete function in a single ```python code block.\n\n"
                    "```python\n" + p + "```",
                }
            ]
            for p in h["prompt"]
        ],
    )
    j = pd.read_parquet(
        f"{D}/NousResearch__json-mode-eval/data/train-00000-of-00001.parquet"
    )
    dump(
        "json",
        [
            [{"role": m["role"], "content": m["content"]} for m in p]
            for p in j["prompt"]
        ],
    )
    n = pd.read_parquet(
        f"{D}/HuggingFaceH4__no_robots/data/test-00000-of-00001.parquet"
    )
    g = n[n.category == "Generation"].head(100)
    dump("write", [[{"role": "user", "content": p}] for p in g["prompt"]])


if __name__ == "__main__":
    main()
