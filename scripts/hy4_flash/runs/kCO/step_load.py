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
"""Calibration load for `place.py`: chat requests at concurrency 1 (no_think, greedy, up
to 384 tokens), a fit set and then a held-out set from other sources, each followed by
`hy4_dump_routes` through /collective_rpc (serve with VLLM_SERVER_DEV_MODE=1 and
HY4_ROUTE_REC=1 on a tree with `record_routes.patch`). Run with python -I (reads
downloaded data).

Fit: no_robots train prompts, MBPP tasks, XSum articles to summarize.
Held-out: no_robots test prompts, HumanEval functions, MMLU-Pro questions with CoT.

Usage: step_load.py DATA_DIR OUT_DIR [N_PER_SOURCE]
"""

import json
import os
import sys
import time
import urllib.request

import pandas as pd

data, out = sys.argv[1], sys.argv[2]
n = int(sys.argv[3]) if len(sys.argv) > 3 else 25
os.makedirs(out, exist_ok=True)
BASE = "http://localhost:8000"


def post(path, body):
    req = urllib.request.Request(
        BASE + path, json.dumps(body).encode(), {"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(req, timeout=600) as r:
        return json.loads(r.read())


def chat(prompt):
    body = {
        "model": "tencent/Hy4-flash-FP8",
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": 384,
        "temperature": 0,
        "chat_template_kwargs": {"reasoning_effort": "no_think"},
    }
    return post("/v1/chat/completions", body)["usage"]["completion_tokens"]


def user_turn(msgs):
    return next(m["content"] for m in msgs if m["role"] == "user")


def parquet(path):
    return pd.read_parquet(f"{data}/{path}")


nr_train = parquet("HuggingFaceH4__no_robots/data/train_sft-00000-of-00001.parquet")
nr_test = parquet("HuggingFaceH4__no_robots/data/test_sft-00000-of-00001.parquet")
mbpp = parquet("google-research-datasets__mbpp/full/train-00000-of-00001.parquet")
xsum = parquet("EdinburghNLP__xsum/data/test-00000-of-00001.parquet")
heval = parquet("openai__openai_humaneval/openai_humaneval/test-00000-of-00001.parquet")
mmlu = parquet("TIGER-Lab__MMLU-Pro/data/test-00000-of-00001.parquet")

fit = (
    [user_turn(m) for m in nr_train["messages"][: 2 * n]]
    + [
        f"Write a Python function for this task, then explain it briefly:\n{t}"
        for t in mbpp["text"][:n]
    ]
    + [
        f"Summarize this article in three sentences:\n\n{d[:3000]}"
        for d in xsum["document"][:n]
    ]
)
step = max(len(mmlu) // n, 1)
held = (
    [user_turn(m) for m in nr_test["messages"][: 2 * n]]
    + [
        f"Complete this Python function and explain the approach:\n\n{p}"
        for p in heval["prompt"][:n]
    ]
    + [
        "Answer this multiple-choice question. Think step by step, then give the "
        "letter.\n\n"
        + q
        + "\n"
        + "\n".join(f"({chr(65 + i)}) {o}" for i, o in enumerate(opts))
        for q, opts in zip(mmlu["question"][::step][:n], mmlu["options"][::step][:n])
    ]
)
print(f"fit {len(fit)} prompts, held-out {len(held)}", flush=True)
for name, prompts in (("fit", fit), ("held", held)):
    t0, tokens = time.time(), 0
    for p in prompts:
        tokens += chat(p)
    dumped = post(
        "/collective_rpc", {"method": "hy4_dump_routes", "args": [f"{out}/{name}.npz"]}
    )
    print(
        f"{name}: {tokens} tokens in {time.time() - t0:.0f} s; dump {dumped}",
        flush=True,
    )
