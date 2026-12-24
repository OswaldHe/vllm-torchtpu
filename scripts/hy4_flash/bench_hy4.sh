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

# Usage: bench_hy4.sh ISL OSL CONC NUM_PROMPTS [tag]
. "$(dirname "${BASH_SOURCE[0]}")/kit_env.sh"
cd "$(dirname "$(realpath "$0")")"
source $VLLM_VENV/bin/activate
mkdir -p logs
ISL=$1 OSL=$2 C=$3 N=$4 TAG=${5:-}
vllm bench serve --backend vllm --model tencent/Hy4-flash-FP8 \
  --base-url http://localhost:8000 --endpoint /v1/completions \
  --dataset-name random --random-input-len $ISL --random-output-len $OSL \
  --ignore-eos --num-prompts $N --max-concurrency $C --seed 0 \
  --percentile-metrics ttft,tpot,itl,e2el --metric-percentiles 50,90,99 \
  --save-result --result-dir bench_hy4 \
  --result-filename isl${ISL}_osl${OSL}_c${C}${TAG}.json \
  > logs/bench_hy4_isl${ISL}_osl${OSL}_c${C}${TAG}.log 2>&1
tail -30 logs/bench_hy4_isl${ISL}_osl${OSL}_c${C}${TAG}.log | grep -E "throughput|TTFT|TPOT|E2EL|Successful|Failed|duration"
