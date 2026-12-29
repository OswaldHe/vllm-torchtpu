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
"""Dev prompts for checks during development: from each tasks_train task,
the first 20 whose id has crc32 % 10 == 0. Writes tasks_val/TASK.jsonl."""

import json
import os
import zlib

ROOT = os.path.dirname(os.path.abspath(__file__))
os.makedirs(f"{ROOT}/tasks_val", exist_ok=True)
for task in ("code", "codenr", "json", "math", "write"):
    with open(f"{ROOT}/tasks_train/{task}.jsonl") as f:
        rows = [json.loads(line) for line in f]
    keep = [r for r in rows if zlib.crc32(r["id"].encode()) % 10 == 0][:20]
    with open(f"{ROOT}/tasks_val/{task}.jsonl", "w") as f:
        for r in keep:
            f.write(json.dumps(r) + "\n")
    print(task, len(rows), "->", len(keep))
