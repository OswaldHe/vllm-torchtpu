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

# Spec-Bench (480 natural prompts, 13 categories), greedy, no_think, up to
# OSL output tokens (stopping at EOS).
# Usage: bench_specbench.sh CONC NUM_PROMPTS TAG [OSL] [TEMP]
# shellcheck source=/dev/null
. "$(dirname "${BASH_SOURCE[0]}")/../kit_env.sh"
cd "$HY4_KIT" || exit 1
# shellcheck source=/dev/null
source "$VLLM_VENV/bin/activate"
mkdir -p logs bench_hy4
C=$1 N=$2 TAG=$3 OSL=${4:-512} TEMP=${5:-0}
vllm bench serve --backend vllm --model tencent/Hy4-flash-FP8 \
  --base-url http://localhost:8000 --endpoint /v1/completions \
  --dataset-name spec_bench \
  --dataset-path "$HY4_KIT/data/spec_bench_dl/question.jsonl" \
  --spec-bench-output-len "$OSL" \
  --chat-template-kwargs '{"reasoning_effort":"no_think"}' \
  --temperature "$TEMP" --num-prompts "$N" --max-concurrency "$C" --seed 0 \
  --percentile-metrics ttft,tpot,itl,e2el --metric-percentiles 50,90,99 \
  --save-result --result-dir bench_hy4 \
  --result-filename "specbench_c${C}_${TAG}.json" \
  > "logs/specbench_c${C}_${TAG}.log" 2>&1
grep -E "throughput|Mean TTFT|Mean TPOT|Median TPOT|Mean E2EL|Successful|Failed|duration|Total generated|acceptance|Acceptance" "logs/specbench_c${C}_${TAG}.log"
