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

# Bucket-only tree copies: tasks_fresh5 c1 (40 a task), c2 (40 a task: requests join a lone request right after its
# second-path steps), c8 (100 a task), 1,024 tokens.
# shellcheck source=/dev/null
. "$(dirname "${BASH_SOURCE[0]}")/../kit_env.sh"
cd "$HY4_KIT" || exit 1
# W and J are lists of client flags, so their expansions stay unquoted.
W="--task-dir tasks_fresh5 --warmup-file dfx/tasks_fresh5/warm.jsonl --max-tokens 1024 --tasks code5,summ5,trans5,reason5"
# shellcheck disable=SC2086
python -I dfx/client.py "${TAG}c1" --conc 1 --n 40 $W > "$RUN/client_c1.log" 2>&1
# shellcheck disable=SC2086
python -I dfx/client.py "${TAG}c2" --conc 2 --n 40 $W > "$RUN/client_c2.log" 2>&1
# shellcheck disable=SC2086
python -I dfx/client.py "${TAG}c8" --conc 8 --n 100 $W > "$RUN/client_c8.log" 2>&1
# Smoke test (no_think) and ARC-Challenge (full test set, greedy, c64); with SWEEP set, the c1 speed sweep.
CHAT_EXTRA='{"chat_template_kwargs": {"reasoning_effort": "no_think"}}' python -I smoke_test.py > "$RUN/smoke.log" 2>&1
mkdir -p "$RUN/eval"
EVAL_OUT=$RUN/eval python -I evals.py arc --concurrency 64 > "$RUN/eval_arc.log" 2>&1
if [ -n "$SWEEP" ]; then C1ONLY=1 ./bench_sweep.sh "$SWEEP" > "$RUN/sweep.log" 2>&1; fi
# JSON and English writing, report only: json-mode-eval (holdout json, 40 / 100 rows), no_robots Extract as
# JSON and Generation (fresh jsonx, write).
J="--max-tokens 1024 --warmup-file dfx/tasks_fresh5/warm.jsonl"
# shellcheck disable=SC2086
python -I dfx/client.py "${TAG}jc1" --conc 1 --n 40 --task-dir tasks_holdout --tasks json $J > "$RUN/client_jc1.log" 2>&1
# shellcheck disable=SC2086
python -I dfx/client.py "${TAG}fc1" --conc 1 --n 40 --task-dir tasks_fresh --tasks jsonx,write $J > "$RUN/client_fc1.log" 2>&1
# shellcheck disable=SC2086
python -I dfx/client.py "${TAG}jc8" --conc 8 --n 100 --task-dir tasks_holdout --tasks json $J > "$RUN/client_jc8.log" 2>&1
# shellcheck disable=SC2086
python -I dfx/client.py "${TAG}fc8" --conc 8 --n 100 --task-dir tasks_fresh --tasks jsonx,write $J > "$RUN/client_fc8.log" 2>&1
