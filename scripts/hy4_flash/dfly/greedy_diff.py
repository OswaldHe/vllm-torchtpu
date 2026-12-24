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
"""Compare two greedy_dump.py outputs: exact matches and the first divergence
(in characters) of each prompt. Usage: python greedy_diff.py A.json B.json"""

import json
import os.path
import sys

a, b = (json.load(open(p)) for p in sys.argv[1:3])
for mode in ("serial", "batched"):
    same = 0
    for x, y in zip(a[mode], b[mode]):
        if x["text"] == y["text"]:
            same += 1
            continue
        n = len(os.path.commonprefix([x["text"], y["text"]]))
        print(f"[{mode}] {x['prompt'][:40]!r}: diverges at char {n} of "
              f"{len(x['text'])}/{len(y['text'])}: {x['text'][n:n+40]!r} vs "
              f"{y['text'][n:n+40]!r}")
    print(f"{mode}: {same}/{len(a[mode])} identical")
