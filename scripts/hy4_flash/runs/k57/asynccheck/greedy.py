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
"""Greedy completions of fixed prompts at concurrency 1; writes token ids to argv[1]."""
import json, sys, urllib.request

PROMPTS = [
    "The history of the Roman Empire can be summarized as follows:",
    "def fibonacci(n):\n    \"\"\"Return the n-th Fibonacci number.\"\"\"\n",
    "Question: A train travels 120 km in 1.5 hours. What is its average speed?\nAnswer:",
    "List ten countries in Africa and their capitals:\n1.",
    "Once upon a time, in a small village by the sea, there lived",
    "The quick brown fox jumps over the lazy dog. " * 40 + "Now write a short poem about it:",
]
out = []
for p in PROMPTS:
    req = {"model": "tencent/Hy4-flash-FP8", "prompt": p, "max_tokens": 200,
           "temperature": 0, "logprobs": 1}
    r = urllib.request.Request("http://localhost:8000/v1/completions",
                               data=json.dumps(req).encode(),
                               headers={"Content-Type": "application/json"})
    d = json.load(urllib.request.urlopen(r, timeout=300))
    c = d["choices"][0]
    out.append({"text": c["text"], "tokens": c["logprobs"]["tokens"],
                "logprobs": c["logprobs"]["token_logprobs"]})
json.dump(out, open(sys.argv[1], "w"))
print("wrote", len(out))
