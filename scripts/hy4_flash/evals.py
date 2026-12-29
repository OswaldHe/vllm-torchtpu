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
"""MMLU-Pro / ARC-Challenge / U-MATH against a vLLM OpenAI endpoint.

Usage: python evals.py {mmlu_pro,arc,umath} [--limit N] [--concurrency C]

- MMLU-Pro: full test set (12,032), official 5-shot CoT prompt per category
  (validation exemplars), answer extracted from "the answer is (X)".
  Reports micro and macro (per-category) accuracy.
- ARC-Challenge: full test set (1,172), 0-shot, letter answer.
- U-MATH: the 900 text-only problems, CoT with a final \\boxed{} answer;
  graded by the served model as judge (U-MATH grades with an LLM judge).
"""

import argparse
import collections
import concurrent.futures as cf
import json
import os
import re
import sys
import time
import urllib.request

import pandas as pd

BASE = os.environ.get("BASE", "http://localhost:8000/v1")
MODEL = os.environ.get("MODEL", "tencent/Hy4-flash-FP8")
DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
OUT = os.environ.get(
    "EVAL_OUT", os.path.join(os.path.dirname(os.path.abspath(__file__)), "eval_out")
)
NO_THINK = {"chat_template_kwargs": {"reasoning_effort": "no_think"}}


def chat(content, max_tokens, temperature=0.0, retries=3):
    body = {
        "model": MODEL,
        "messages": [{"role": "user", "content": content}],
        "max_tokens": max_tokens,
        "temperature": temperature,
        **NO_THINK,
    }
    for attempt in range(retries):
        try:
            req = urllib.request.Request(
                f"{BASE}/chat/completions",
                data=json.dumps(body).encode(),
                headers={"Content-Type": "application/json"},
            )
            with urllib.request.urlopen(req, timeout=1800) as r:
                d = json.load(r)
            return d["choices"][0]["message"]["content"] or "", d["usage"]
        except Exception as e:  # noqa: BLE001
            if attempt == retries - 1:
                return f"<<error {e}>>", {"completion_tokens": 0, "prompt_tokens": 0}
            time.sleep(5)


LETTERS = "ABCDEFGHIJ"


def mmlu_pro_items():
    test = pd.read_parquet(
        f"{DATA}/TIGER-Lab__MMLU-Pro/data/test-00000-of-00001.parquet"
    )
    val = pd.read_parquet(
        f"{DATA}/TIGER-Lab__MMLU-Pro/data/validation-00000-of-00001.parquet"
    )

    def fmt(row, with_answer):
        s = "Question:\n" + row["question"] + "\nOptions:\n"
        for i, opt in enumerate(row["options"]):
            s += f"{LETTERS[i]}. {opt}\n"
        if with_answer:
            cot = row["cot_content"].replace(
                "A: Let's think step by step.", "Answer: Let's think step by step."
            )
            s += cot + "\n\n"
        else:
            s += "Answer: Let's think step by step."
        return s

    shots = {
        c: [fmt(r, True) for _, r in g.iterrows()] for c, g in val.groupby("category")
    }
    items = []
    for _, row in test.iterrows():
        cat = row["category"]
        prompt = (
            f"The following are multiple choice questions (with answers) about {cat}. "
            'Think step by step and then finish your answer with "the answer is (X)" '
            "where X is the correct letter choice.\n\n"
            + "".join(shots[cat][:5])
            + fmt(row, False)
        )
        items.append(
            dict(
                id=int(row["question_id"]), group=cat, prompt=prompt, gold=row["answer"]
            )
        )
    return items


def mmlu_pro_extract(text):
    for pat in (r"answer is \(?([A-J])\)?", r"[aA]nswer:\s*\(?([A-J])\)?"):
        m = re.findall(pat, text)
        if m:
            return m[-1]
    m = re.findall(r"\b([A-J])\b(?!.*\b[A-J]\b)", text, re.S)
    return m[-1] if m else None


def arc_items():
    test = pd.read_parquet(
        f"{DATA}/allenai__ai2_arc/ARC-Challenge/test-00000-of-00001.parquet"
    )
    items = []
    for _, row in test.iterrows():
        labels = list(row["choices"]["label"])
        texts = list(row["choices"]["text"])
        opts = "\n".join(f"{label}. {t}" for label, t in zip(labels, texts))
        prompt = (
            f"Question: {row['question']}\n{opts}\n\n"
            "Answer with the label of the correct option only."
        )
        items.append(
            dict(
                id=row["id"],
                group="arc",
                prompt=prompt,
                gold=row["answerKey"],
                labels=labels,
            )
        )
    return items


def arc_extract(text, labels):
    t = text.strip()
    m = re.match(r"^\(?([A-E1-5])\)?(?:[.):\s]|$)", t)
    if m and m.group(1) in labels:
        return m.group(1)
    m = re.findall(r"\b([A-E1-5])\b", t)
    m = [x for x in m if x in labels]
    return m[0] if m else None


def umath_items():
    d = pd.read_parquet(f"{DATA}/toloka__u-math/data/test-00000-of-00001.parquet")
    d = d[~d["has_image"]]
    items = []
    for _, row in d.iterrows():
        prompt = (
            row["problem_statement"]
            + "\n\nSolve the problem step by step. Put the final answer in \\boxed{}."
        )
        items.append(
            dict(
                id=row["uuid"],
                group=row["subject"],
                prompt=prompt,
                gold=row["golden_answer"],
                problem=row["problem_statement"],
            )
        )
    return items


JUDGE = """You are grading a student's answer to a university-level math problem.

Problem:
{problem}

Reference answer:
{gold}

Student's final answer (the end of their solution):
{answer}

Is the student's final answer mathematically equivalent to the reference answer \
(all parts, up to equivalent forms, rounding of the reference's precision, \
and an arbitrary constant of integration)? Reply with exactly one word: YES or NO."""


def last_boxed(text):
    i = text.rfind("\\boxed")
    if i < 0:
        return text[-1500:]
    j = text.find("{", i)
    depth, k = 0, j
    while k < len(text):
        if text[k] == "{":
            depth += 1
        elif text[k] == "}":
            depth -= 1
            if depth == 0:
                return text[j + 1 : k]
        k += 1
    return text[i:]


def run(task, items, concurrency, max_tokens):
    os.makedirs(OUT, exist_ok=True)
    path = f"{OUT}/{task}.jsonl"
    done = {}
    if os.path.exists(path):
        with open(path) as f:
            for line in f:
                r = json.loads(line)
                if not r["response"].startswith("<<error"):
                    done[r["id"]] = r
    todo = [it for it in items if it["id"] not in done]
    print(
        f"{task}: {len(items)} items, {len(done)} cached, {len(todo)} to run",
        flush=True,
    )
    t0 = time.time()
    toks = 0
    with open(path, "a") as f, cf.ThreadPoolExecutor(concurrency) as pool:
        futs = {pool.submit(chat, it["prompt"], max_tokens): it for it in todo}
        for n, fut in enumerate(cf.as_completed(futs), 1):
            it = futs[fut]
            text, usage = fut.result()
            toks += usage["completion_tokens"]
            rec = {k: v for k, v in it.items() if k != "prompt"}
            rec.update(response=text, usage=usage)
            if task == "umath":
                answer = last_boxed(text)
                verdict, _ = chat(
                    JUDGE.format(problem=it["problem"], gold=it["gold"], answer=answer),
                    8,
                )
                rec.update(answer=answer, judge=verdict)
            f.write(json.dumps(rec, default=str) + "\n")
            f.flush()
            done[it["id"]] = rec
            if n % 200 == 0:
                el = time.time() - t0
                print(
                    f"  {n}/{len(todo)} {el:.0f}s {toks / el:.0f} out tok/s", flush=True
                )
    return [done[it["id"]] for it in items]


def score(task, recs):
    by = collections.defaultdict(list)
    for r in recs:
        if task == "mmlu_pro":
            ok = mmlu_pro_extract(r["response"]) == r["gold"]
        elif task == "arc":
            ok = arc_extract(r["response"], r["labels"]) == r["gold"]
        else:
            ok = r["judge"].strip().upper().startswith("YES")
        by[r["group"]].append(ok)
    allv = [x for v in by.values() for x in v]
    micro = 100 * sum(allv) / len(allv)
    macro = 100 * sum(sum(v) / len(v) for v in by.values()) / len(by)
    errors = sum(r["response"].startswith("<<error") for r in recs)
    trunc = sum(r["usage"].get("completion_tokens", 0) >= MAXTOK[task] for r in recs)
    summary = dict(
        task=task,
        n=len(allv),
        micro=round(micro, 2),
        macro=round(macro, 2),
        errors=errors,
        hit_max_tokens=trunc,
        per_group={k: round(100 * sum(v) / len(v), 1) for k, v in sorted(by.items())},
    )
    print(json.dumps(summary, indent=1))
    with open(f"{OUT}/{task}_summary.json", "w") as f:
        json.dump(summary, f, indent=1)


MAXTOK = {"mmlu_pro": 4096, "arc": 16, "umath": 6144}

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("task", choices=["mmlu_pro", "arc", "umath"])
    ap.add_argument("--limit", type=int)
    ap.add_argument("--concurrency", type=int, default=64)
    a = ap.parse_args()
    items = {"mmlu_pro": mmlu_pro_items, "arc": arc_items, "umath": umath_items}[
        a.task
    ]()
    if a.limit:
        items = items[: a.limit]
    recs = run(a.task, items, a.concurrency, MAXTOK[a.task])
    score(a.task, recs)
    sys.exit(0)
