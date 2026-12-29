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
"""Fresh confirmation sets (dfx/tasks_fresh{N}/), each fixed before any run on it: rows
no evaluation, tuning or training dump has used (make_train.py took alpaca 0-5999, XSum
test 0-1999, WMT16 de-en validation+test 0-1999 and MMLU-Pro test rows 0, 6, 12, ...).

Usage: python -I dfx/make_fresh2.py [N]  (from the kit directory; N = 2 to 5, default 2)
Set 2 (each later set adds 200 to the alpaca rows and 100 to the XSum and WMT16 rows):
- code2:   python_code_instructions_18k_alpaca 6000-6099 (instruction, then input)
- summ2:   XSum test 2000-2099, summarized in a few sentences
- trans2:  WMT16 de-en (validation then test) 2000-2099, German to English
- reason2: MMLU-Pro test rows 1, 7, 13, ... (the first 100; set N starts at row
           N - 1), answered with reasons
- warm:    alpaca 6100-6101 (warm-up only)
"""

import glob
import json
import os
import sys

import pandas as pd

KIT = os.environ.get("HY4_KIT") or os.path.abspath(
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
)

N = int(sys.argv[1]) if len(sys.argv) > 1 else 2
assert N in (2, 3, 4, 5), N
D = f"{KIT}/data"
OUT = f"{KIT}/dfx/tasks_fresh{N}"
A0 = 6000 + 200 * (N - 2)
X0 = 2000 + 100 * (N - 2)


def dump(name, rows, start):
    with open(os.path.join(OUT, f"{name}.jsonl"), "w") as f:
        for i, content in enumerate(rows):
            f.write(
                json.dumps(
                    {
                        "id": f"{name}-{start + i}",
                        "messages": [{"role": "user", "content": content}],
                    }
                )
                + "\n"
            )
    print(name, len(rows))


os.makedirs(OUT, exist_ok=True)
a = pd.read_parquet(
    glob.glob(f"{D}/iamtarun__python_code_instructions_18k_alpaca/data/*.parquet")[0]
)


def code(r):
    return r.instruction + (f"\n\n{r.input}" if r.input else "")


dump(f"code{N}", [code(r) for r in a.iloc[A0 : A0 + 100].itertuples()], A0)
dump("warm", [code(r) for r in a.iloc[A0 + 100 : A0 + 102].itertuples()], A0 + 100)
x = pd.read_parquet(f"{D}/EdinburghNLP__xsum/data/test-00000-of-00001.parquet")
dump(
    f"summ{N}",
    [
        "Summarize the following article in a few sentences.\n\n" + d[:4000]
        for d in x.document[X0 : X0 + 100]
    ],
    X0,
)
w = pd.concat(
    [
        pd.read_parquet(f"{D}/wmt__wmt16/de-en/{s}-00000-of-00001.parquet")
        for s in ("validation", "test")
    ]
)
dump(
    f"trans{N}",
    ["Translate German to English: " + t["de"] for t in w.translation[X0 : X0 + 100]],
    X0,
)
m = pd.read_parquet(f"{D}/TIGER-Lab__MMLU-Pro/data/test-00000-of-00001.parquet").iloc[
    N - 1 :: 6
]
dump(
    f"reason{N}",
    [
        r.question
        + "\n\n"
        + "\n".join(f"{chr(65 + i)}. {o}" for i, o in enumerate(r.options))
        + "\n\nGive the answer and explain your reasoning."
        for r in m.head(100).itertuples()
    ],
    N - 1,
)
