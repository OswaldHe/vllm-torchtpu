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

# Run ARC-Challenge, U-MATH and MMLU-Pro in turn against the server on :8000.
# shellcheck source=/dev/null
. "$(dirname "${BASH_SOURCE[0]}")/kit_env.sh"
cd "$(dirname "$(realpath "$0")")" || exit 1
PY=$VLLM_VENV/bin/python
mkdir -p logs
$PY evals.py arc --concurrency 64 > logs/eval_arc.log 2>&1
$PY evals.py umath --concurrency 64 > logs/eval_umath.log 2>&1
# The reported U-MATH score: the served model judges every \boxed{} part again.
$PY umath_rejudge.py > logs/eval_umath_rejudge.log 2>&1
$PY evals.py mmlu_pro --concurrency 64 > logs/eval_mmlu_pro.log 2>&1
echo EVALS_DONE
