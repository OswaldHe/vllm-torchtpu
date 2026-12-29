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
"""Compare the generated texts of two `vllm bench serve --save-detailed` results.

Usage: same_outputs.py BASE.json NEW.json
Prints how many outputs are equal and, for each one that differs, the character where
the two first part. Exits 1 if any differs.
"""

import json
import sys


def texts(path: str) -> list[str]:
    with open(path) as f:
        return json.load(f)["generated_texts"]


def main() -> int:
    base, new = texts(sys.argv[1]), texts(sys.argv[2])
    if len(base) != len(new):
        print(f"{len(base)} outputs against {len(new)}")
        return 1
    differ = 0
    for i, (a, b) in enumerate(zip(base, new)):
        if a == b:
            continue
        differ += 1
        at = next(
            (k for k, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b))
        )
        print(f"output {i}: first differs at character {at} of {len(a)} / {len(b)}")
    print(f"{len(base) - differ} of {len(base)} outputs equal")
    return 1 if differ else 0


if __name__ == "__main__":
    sys.exit(main())
