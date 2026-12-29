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
"""Re-judge cached U-MATH responses: every \\boxed{} part, explicit verdict."""

import concurrent.futures as cf
import json
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import evals  # noqa: E402

JUDGE = """You are grading a student's answer to a university-level math problem.

Problem:
{problem}

Reference answer:
{gold}

Student's final answer(s):
{answer}

Decide whether the student's final answer is mathematically equivalent to the \
reference answer: every part must match, up to equivalent forms, rounding to \
the reference's precision, and an arbitrary constant of integration. Reason \
briefly if needed, then end with a final line that is exactly \
"VERDICT: YES" or "VERDICT: NO"."""


def boxed_all(text):
    parts, i = [], 0
    while True:
        i = text.find("\\boxed", i)
        if i < 0:
            break
        j = text.find("{", i)
        if j < 0:
            break
        depth, k = 0, j
        while k < len(text):
            if text[k] == "{":
                depth += 1
            elif text[k] == "}":
                depth -= 1
                if depth == 0:
                    break
            k += 1
        parts.append(text[j + 1 : k])
        i = k
    return parts


def answer_of(response):
    parts = boxed_all(response)
    if not parts:
        return response[-2000:]
    if len(parts) == 1:
        return parts[0]
    return "\n".join(f"({n}) {p}" for n, p in enumerate(parts, 1))


def judge(rec):
    answer = answer_of(rec["response"])
    text, _ = evals.chat(
        JUDGE.format(problem=rec["problem"], gold=rec["gold"], answer=answer), 1024
    )
    verdicts = re.findall(r"VERDICT:\s*(YES|NO)", text.upper())
    return rec, answer, text, (verdicts[-1] == "YES") if verdicts else None


with open(f"{evals.OUT}/umath.jsonl") as f:
    recs = [json.loads(line) for line in f]
out = []
with cf.ThreadPoolExecutor(32) as pool:
    for rec, answer, text, ok in pool.map(judge, recs):
        out.append(dict(rec, answer2=answer, judge2=text, ok2=ok))
with open(f"{evals.OUT}/umath_rejudged.json", "w") as f:
    json.dump(out, f)
unparsed = sum(r["ok2"] is None for r in out)
groups = {}
for r in out:
    groups.setdefault(r["group"], []).append(bool(r["ok2"]))
micro = 100 * sum(sum(v) for v in groups.values()) / len(out)
first = 100 * sum(r["judge"].strip().upper().startswith("YES") for r in out) / len(out)
print(
    json.dumps(
        dict(
            n=len(out),
            first_pass=round(first, 2),
            rejudged=round(micro, 2),
            unparsed=unparsed,
            per_group={
                k: round(100 * sum(v) / len(v), 1) for k, v in sorted(groups.items())
            },
        ),
        indent=1,
    )
)
