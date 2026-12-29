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
"""Spec-Bench tasks for dfx/client.py (dfx/tasks_specbench/), first turns only.

Usage: python -I dfx/make_specbench.py   (from the kit directory)
One file per Spec-Bench category group: translation, summarization, qa,
math_reasoning, rag (80 each) and mt_bench (the 80 MT-Bench questions).
None of the dfx design was tuned on these.
"""

import json
import os
import shutil

KIT = os.environ.get("HY4_KIT") or os.path.abspath(
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
)

SRC = f"{KIT}/data/spec_bench_dl/question.jsonl"
OUT = f"{KIT}/dfx/tasks_specbench"
GROUPS = ("translation", "summarization", "qa", "math_reasoning", "rag")

os.makedirs(OUT, exist_ok=True)
with open(SRC) as f:
    qs = [json.loads(line) for line in f]
for group in (*GROUPS, "mt_bench"):
    rows = [
        q
        for q in qs
        if (q["category"] == group)
        or (group == "mt_bench" and q["category"] not in GROUPS)
    ]
    with open(os.path.join(OUT, f"{group}.jsonl"), "w") as f:
        for q in rows:
            f.write(
                json.dumps(
                    {
                        "id": f"{group}-{q['question_id']}",
                        "messages": [{"role": "user", "content": q["turns"][0]}],
                    }
                )
                + "\n"
            )
    print(group, len(rows))
shutil.copy("dfx/tasks_holdout/warm.jsonl", os.path.join(OUT, "warm.jsonl"))
