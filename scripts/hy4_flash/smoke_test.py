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
"""Smoke test: ask simple questions with known answers and check the replies."""

import json
import os
import re
import sys
import time
import urllib.request

BASE = "http://localhost:8000/v1"
MODEL = os.environ.get("MODEL", "tencent/Hy4-flash-FP8")
EXTRA = json.loads(os.environ.get("CHAT_EXTRA", "{}"))

# (prompt, regex the answer must match, max_tokens)
CHAT_CASES = [
    ("What is the capital of France? Answer in one word.", r"\bParis\b", 16),
    ("What is 17 * 23? Reply with only the number.", r"\b391\b", 16),
    ("Which planet is known as the Red Planet? One word.", r"\bMars\b", 16),
    ("Who wrote 'Romeo and Juliet'? Give just the name.", r"Shakespeare", 24),
    (
        "Translate 'good morning' into Spanish. Reply with the translation only.",
        r"(?i)buenos d[ií]as",
        16,
    ),
    ("What is the chemical symbol for gold?", r"\bAu\b", 32),
    (
        "Write a Python function `add(a, b)` that returns the sum. Code only.",
        r"def add\(a, ?b\)",
        96,
    ),
    (
        "List the first five prime numbers, comma separated.",
        r"2,\s*3,\s*5,\s*7,\s*11",
        32,
    ),
    (
        "Explain in two sentences why the sky is blue.",
        r"(?i)(scatter|rayleigh|wavelength)",
        128,
    ),
]

COMPLETION_CASES = [
    ("The quick brown fox jumps over the lazy", r"(?i)\bdog\b", 8),
    ("1, 2, 3, 4, 5,", r"6", 8),
]


def post(path, body):
    req = urllib.request.Request(
        BASE + path,
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=300) as r:
        return json.load(r)


def looks_garbled(text):
    """Heuristics for broken output: empty, replacement chars, heavy repetition."""
    if not text.strip():
        return "empty"
    if "\ufffd" in text:
        return "replacement character"
    words = text.split()
    if len(words) >= 12 and len(set(words)) / len(words) < 0.3:
        return "highly repetitive"
    return None


failures = 0
total = 0
for prompt, pattern, max_tokens in CHAT_CASES:
    total += 1
    t0 = time.time()
    out = post(
        "/chat/completions",
        {
            "model": MODEL,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens,
            "temperature": 0,
            **EXTRA,
        },
    )
    text = out["choices"][0]["message"]["content"] or ""
    dt = time.time() - t0
    bad = looks_garbled(text)
    ok = bool(re.search(pattern, text)) and not bad
    failures += not ok
    print(f"[{'PASS' if ok else 'FAIL'}] ({dt:.2f}s) chat: {prompt}")
    print(f"       -> {text.strip()!r}" + (f"  [{bad}]" if bad else ""))

for prompt, pattern, max_tokens in COMPLETION_CASES:
    total += 1
    out = post(
        "/completions",
        {
            "model": MODEL,
            "prompt": prompt,
            "max_tokens": max_tokens,
            "temperature": 0,
        },
    )
    text = out["choices"][0]["text"]
    ok = bool(re.search(pattern, text))
    failures += not ok
    print(f"[{'PASS' if ok else 'FAIL'}] completion: {prompt!r}")
    print(f"       -> {text!r}")

# A longer free-form generation, checked only for coherence.
total += 1
out = post(
    "/chat/completions",
    {
        "model": MODEL,
        "messages": [
            {
                "role": "user",
                "content": "Write a short paragraph (about 120 words) describing how a "
                "TPU differs from a CPU.",
            }
        ],
        "max_tokens": 300,
        "temperature": 0,
        **EXTRA,
    },
)
text = out["choices"][0]["message"]["content"]
bad = looks_garbled(text)
failures += bool(bad)
print(
    f"[{'FAIL' if bad else 'PASS'}] long-form coherence" + (f" [{bad}]" if bad else "")
)
print(text)

# Long-context recall: a fact buried in ~8k tokens of filler; DSA layers
# must select it beyond the 512-token windows and the 2048-token budget.
total += 1
filler = " ".join(
    f"Note {i}: the weather on day {i} was mild and uneventful." for i in range(480)
)
half = len(filler) // 3
haystack = (
    filler[:half] + " The secret passphrase is 'violet-kangaroo-42'. " + filler[half:]
)
out = post(
    "/chat/completions",
    {
        "model": MODEL,
        "messages": [
            {
                "role": "user",
                "content": haystack
                + "\n\nWhat is the secret passphrase? Reply with it only.",
            }
        ],
        "max_tokens": 32,
        "temperature": 0,
        **EXTRA,
    },
)
text = out["choices"][0]["message"]["content"] or ""
ok = "violet-kangaroo-42" in text
failures += not ok
print(
    f"[{'PASS' if ok else 'FAIL'}] long-context recall "
    f"({out['usage']['prompt_tokens']} prompt tokens) -> {text.strip()!r}"
)

print(f"\n{total - failures}/{total} passed")
sys.exit(1 if failures else 0)
