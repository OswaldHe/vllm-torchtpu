#!/bin/bash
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
# Commands of dfx/memory_drive.sh against a running server: the held-out
# HumanEval prompts at concurrency 1 and 8 (greedy, up to 1,024 tokens).
# shellcheck source=/dev/null
. "$(dirname "${BASH_SOURCE[0]}")/../kit_env.sh"
cd "$HY4_KIT" || exit 1
W="--task-dir tasks_holdout --warmup-file dfx/tasks_holdout/warm.jsonl --n 100 --max-tokens 1024 --tasks code"
# W is a list of words.
# shellcheck disable=SC2086
python -I dfx/client.py "${TAG}c1" --conc 1 $W > "$RUN/client_c1.log" 2>&1
# shellcheck disable=SC2086
python -I dfx/client.py "${TAG}c8" --conc 8 $W > "$RUN/client_c8.log" 2>&1
