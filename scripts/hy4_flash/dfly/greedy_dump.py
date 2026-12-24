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
"""Greedy chat completions for fixed prompts, saved as JSON, to diff a
speculative server's outputs against a plain one's.

Usage: python greedy_dump.py OUT.json [max_tokens]
"""

import concurrent.futures
import json
import sys
import urllib.request

BASE = "http://localhost:8000/v1"
MODEL = "tencent/Hy4-flash-FP8"
PROMPTS = [
    "What is the capital of France? Answer in one word.",
    "Explain in three sentences why the sky is blue.",
    "Write a Python function that returns the n-th Fibonacci number iteratively.",
    "List the planets of the solar system in order from the sun.",
    "Solve step by step: a train travels 120 km in 1.5 hours. What is its "
    "average speed in km/h?",
    "Summarize the plot of Romeo and Juliet in one paragraph.",
    "What are the main differences between TCP and UDP?",
    "Translate into French: 'The weather is nice today and we are going to "
    "the park.'",
    "Compute the derivative of x^3 * sin(x) and explain each step.",
    "Write a haiku about autumn leaves.",
    "Give three tips for writing clear technical documentation.",
    "What is 1234 + 5678? Show your work.",
]


def ask(prompt: str, max_tokens: int) -> dict:
    body = {
        "model": MODEL,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0,
        "max_tokens": max_tokens,
        "chat_template_kwargs": {"reasoning_effort": "no_think"},
    }
    req = urllib.request.Request(
        BASE + "/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=600) as r:
        out = json.load(r)
    return {
        "prompt": prompt,
        "text": out["choices"][0]["message"]["content"],
        "tokens": out["usage"]["completion_tokens"],
    }


def main() -> None:
    path = sys.argv[1]
    max_tokens = int(sys.argv[2]) if len(sys.argv) > 2 else 256
    # One at a time, then all at once: batch shapes differ between the two.
    serial = [ask(p, max_tokens) for p in PROMPTS]
    with concurrent.futures.ThreadPoolExecutor(len(PROMPTS)) as pool:
        batched = list(pool.map(lambda p: ask(p, max_tokens), PROMPTS))
    with open(path, "w") as f:
        json.dump({"serial": serial, "batched": batched}, f, indent=1)
    same = sum(a["text"] == b["text"] for a, b in zip(serial, batched))
    print(f"wrote {path}: serial == batched for {same}/{len(PROMPTS)}")


main()
