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
"""Real-text calibration load: MMLU-Pro test questions (a fixed sample across subjects)
plus U-MATH problems, answered with no_think chat at concurrency 32, up to 768 tokens each.
Run with python -I (reads downloaded data)."""
import os
KIT = os.environ.get("HY4_KIT") or os.path.abspath(
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../..")
)

import concurrent.futures as cf
import json
import sys
import urllib.request

import pandas as pd

DATA = f"{KIT}/data"
N_MMLU, N_UMATH = int(sys.argv[1]), int(sys.argv[2])
SEED = int(sys.argv[3]) if len(sys.argv) > 3 else 7

mmlu = pd.read_parquet(f"{DATA}/TIGER-Lab__MMLU-Pro/data/test-00000-of-00001.parquet")
mmlu = mmlu.sample(n=N_MMLU, random_state=SEED)
umath = pd.read_parquet(f"{DATA}/toloka__u-math/data/test-00000-of-00001.parquet")
umath = umath.sample(n=N_UMATH, random_state=SEED)
prompts = []
for _, row in mmlu.iterrows():
    opts = "\n".join(f"{chr(65 + i)}. {o}" for i, o in enumerate(row["options"]))
    prompts.append(f"{row['question']}\n\n{opts}\n\nThink step by step, then answer with the letter.")
for _, row in umath.iterrows():
    prompts.append(f"{row['problem_statement']}\n\nSolve it step by step.")


def ask(prompt: str) -> int:
    body = json.dumps({
        "model": "tencent/Hy4-flash-FP8",
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": 768,
        "temperature": 0.0,
        "chat_template_kwargs": {"reasoning_effort": "no_think"},
    }).encode()
    req = urllib.request.Request("http://localhost:8000/v1/chat/completions", body,
                                 {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=1200) as r:
        usage = json.load(r)["usage"]
    return usage["prompt_tokens"] + usage["completion_tokens"]


with cf.ThreadPoolExecutor(32) as pool:
    total = sum(pool.map(ask, prompts))
print(f"{len(prompts)} prompts, {total} tokens")
