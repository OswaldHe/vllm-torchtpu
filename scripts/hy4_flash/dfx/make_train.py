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
"""Training prompts for the drafter correction (dfx/tasks_train/), disjoint
from every prompt any evaluation uses (in-sample tasks/, tasks_holdout/,
tasks_fresh/, tasks_specbench/).
Usage: python -I dfx/make_train.py   (from the kit directory)
- code:  MBPP (all 974), half as a request in words, half as a function stub
         to complete (HumanEval's format, none of its problems).
- codenr: no_robots train "Coding" 200-333 (evaluations use 0-199).
- json:  no_robots train "Closed QA", "Classify", "Summarize" answered as one
         JSON object (evaluations use only "Extract").
- write: no_robots train "Generation" 0-199 and 300-899, "Brainstorm" 0-299,
         "Rewrite" 0-299, "Open QA" 0-299, "Chat" 0-199 (evaluations use
         train Generation 200-299 and the test split).
- math:  U-Math problems without images, 0-149 (no evaluation uses U-Math in
         this directory; Spec-Bench's math is GSM8K).
scripts/hy4_flash_train_dfly_correction.py validates on the requests whose
id hashes to 0 mod 10.
A second, larger set (dfx/tasks_train2/), equally disjoint:
- code:  python_code_instructions_18k_alpaca 0-2999 (instruction, then input).
- json:  no_robots train "Open QA" 300- and "Chat" 200- answered as one JSON
         object.
- write: no_robots train "Generation" 900-, "Open QA" 300-, "Brainstorm" 300-,
         "Chat" 200-, "Rewrite" 300-.
- math:  U-Math problems without images, 150-.
A third set (dfx/tasks_train3/) adds tasks the first two lack, from sources no
evaluation uses (Spec-Bench draws on WMT14, CNN/DailyMail and Natural Questions; checked
for overlap):
- translate: WMT16 de-en validation and test, 0-1999, "Translate German to
             English: ...".
- summarize: XSum test articles 0-1999.
- passage:   SQuAD validation, one question per context (2,067 contexts), 0-1999.
- choice:    MMLU-Pro test, every sixth question, 0-1999, answered with reasons.
- code:      python_code_instructions_18k_alpaca 3000-5999.
"""

import glob
import json
import os
import re

import pandas as pd

KIT = os.environ.get("HY4_KIT") or os.path.abspath(
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
)

D = f"{KIT}/data"
OUT = f"{KIT}/dfx/tasks_train"
JSON_SYSTEM = (
    "You are a helpful assistant that answers in JSON. Reply with a single JSON "
    "object that holds the answer, and nothing else."
)


def dump(name, rows):
    with open(os.path.join(OUT, f"{name}.jsonl"), "w") as f:
        for i, msgs in enumerate(rows):
            f.write(json.dumps({"id": f"{name}-{i}", "messages": msgs}) + "\n")
    print(name, len(rows))


def stub(text, code, test):
    """The reference solution's signature with the task as its docstring."""
    m = re.search(r"^def (\w+)\((.*?)\)\s*:", code, re.M)
    if m is None:
        return None
    return (
        f'def {m.group(1)}({m.group(2)}):\n    """{text}\n    >>> '
        f'{test.removeprefix("assert ").strip()}\n    """\n'
    )


os.makedirs(OUT, exist_ok=True)
m = pd.concat(
    [
        pd.read_parquet(
            f"{D}/google-research-datasets__mbpp/full/{s}-00000-of-00001.parquet"
        )
        for s in ("train", "validation", "prompt", "test")
    ]
)
code = []
for i, r in enumerate(m.itertuples()):
    s = stub(r.text, r.code, r.test_list[0]) if i % 2 else None
    if s is None:
        code.append(
            [
                {
                    "role": "user",
                    "content": f"{r.text} Your code should pass this test:\n"
                    f"{r.test_list[0]}\n"
                    "Reply with the function in a single ```python code block.",
                }
            ]
        )
    else:
        code.append(
            [
                {
                    "role": "user",
                    "content": "Complete the following Python function. Reply with "
                    "the complete function in a single ```python code block.\n\n"
                    "```python\n" + s + "```",
                }
            ]
        )
dump("code", code)
t = pd.read_parquet(f"{D}/HuggingFaceH4__no_robots/data/train-00000-of-00001.parquet")


def cat(c):
    return t[t.category == c].prompt.tolist()


dump("codenr", [[{"role": "user", "content": p}] for p in cat("Coding")[200:]])
js = cat("Closed QA") + cat("Classify") + cat("Summarize")
js = [js[i] for i in sorted(range(len(js)), key=lambda i: (i % 10, i))]
dump(
    "json",
    [
        [{"role": "system", "content": JSON_SYSTEM}, {"role": "user", "content": p}]
        for p in js
    ],
)
write = (
    cat("Generation")[:200]
    + cat("Generation")[300:900]
    + cat("Brainstorm")[:300]
    + cat("Rewrite")[:300]
    + cat("Open QA")[:300]
    + cat("Chat")[:200]
)
# Interleaved so the validation tail holds every category.
write = [write[i] for i in sorted(range(len(write)), key=lambda i: (i % 10, i))]
dump("write", [[{"role": "user", "content": p}] for p in write])
u = pd.read_parquet(f"{D}/toloka__u-math/data/test-00000-of-00001.parquet")
u = u[~u.has_image].problem_statement.tolist()[:150]
dump("math", [[{"role": "user", "content": p}] for p in u])

OUT = f"{KIT}/dfx/tasks_train2"
os.makedirs(OUT, exist_ok=True)
a = pd.read_parquet(
    glob.glob(f"{D}/iamtarun__python_code_instructions_18k_alpaca/data/*.parquet")[0]
)
dump(
    "code",
    [
        [
            {
                "role": "user",
                "content": r.instruction + (f"\n\n{r.input}" if r.input else ""),
            }
        ]
        for r in a.head(3000).itertuples()
    ],
)


def shuffle(xs):
    return [xs[i] for i in sorted(range(len(xs)), key=lambda i: (i % 10, i))]


dump(
    "json",
    [
        [{"role": "system", "content": JSON_SYSTEM}, {"role": "user", "content": p}]
        for p in shuffle(cat("Open QA")[300:] + cat("Chat")[200:])
    ],
)
dump(
    "write",
    [
        [{"role": "user", "content": p}]
        for p in shuffle(
            cat("Generation")[900:]
            + cat("Open QA")[300:]
            + cat("Brainstorm")[300:]
            + cat("Chat")[200:]
            + cat("Rewrite")[300:]
        )
    ],
)
u = pd.read_parquet(f"{D}/toloka__u-math/data/test-00000-of-00001.parquet")
dump(
    "math",
    [
        [{"role": "user", "content": p}]
        for p in u[~u.has_image].problem_statement.tolist()[150:]
    ],
)

OUT = f"{KIT}/dfx/tasks_train3"
os.makedirs(OUT, exist_ok=True)
w = pd.concat(
    [
        pd.read_parquet(f"{D}/wmt__wmt16/de-en/{s}-00000-of-00001.parquet")
        for s in ("validation", "test")
    ]
)
dump(
    "translate",
    [
        [{"role": "user", "content": "Translate German to English: " + t["de"]}]
        for t in w.translation[:2000]
    ],
)
x = pd.read_parquet(f"{D}/EdinburghNLP__xsum/data/test-00000-of-00001.parquet")
dump(
    "summarize",
    [
        [
            {
                "role": "user",
                "content": "Summarize the following article in a few "
                "sentences.\n\n" + d[:4000],
            }
        ]
        for d in x.document[:2000]
    ],
)
q = pd.read_parquet(
    f"{D}/rajpurkar__squad/plain_text/validation-00000-of-00001.parquet"
)
q = q.drop_duplicates("context")
dump(
    "passage",
    [
        [
            {
                "role": "user",
                "content": "Answer the question from the passage.\n\nPassage: "
                f"{r.context}\n\nQuestion: {r.question}",
            }
        ]
        for r in q.head(2000).itertuples()
    ],
)
m = pd.read_parquet(f"{D}/TIGER-Lab__MMLU-Pro/data/test-00000-of-00001.parquet").iloc[
    ::6
]
dump(
    "choice",
    [
        [
            {
                "role": "user",
                "content": r.question
                + "\n\n"
                + "\n".join(f"{chr(65 + i)}. {o}" for i, o in enumerate(r.options))
                + "\n\nGive the answer and explain your reasoning.",
            }
        ]
        for r in m.head(2000).itertuples()
    ],
)
dump(
    "code",
    [
        [
            {
                "role": "user",
                "content": r.instruction + (f"\n\n{r.input}" if r.input else ""),
            }
        ]
        for r in a.iloc[3000:6000].itertuples()
    ],
)
