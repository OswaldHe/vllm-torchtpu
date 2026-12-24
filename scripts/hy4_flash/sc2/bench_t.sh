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

# Like bench.sh, but at a fixed temperature (TEMP, default 0: greedy) for A/B
# runs whose DFly acceptance follows the same prompts. Usage:
#   bench_t.sh TAG [spec ...]   spec = "ISL CONC PROMPTS"
. "$(dirname "${BASH_SOURCE[0]}")/../kit_env.sh"
TAG=$1; shift
TEMP=${TEMP:-0}
cd $HY4_KIT
source $VLLM_VENV/bin/activate
mkdir -p logs bench_hy4
SPECS=("$@")
[ ${#SPECS[@]} -eq 0 ] && SPECS=("1024 1 6" "1024 8 32" "1024 32 128" "8192 1 4" "8192 8 32" "16384 1 3" "16384 8 16" "32768 1 3" "32768 8 16")
for spec in "${SPECS[@]}"; do
  set -- $spec
  ISL=$1 C=$2 N=$3
  LOG=logs/bench_t${TEMP}_isl${ISL}_c${C}${TAG}.log
  B=$(dfly/accept.sh)
  echo "== isl $ISL c$C"
  vllm bench serve --backend vllm --model tencent/Hy4-flash-FP8 \
    --base-url http://localhost:8000 --endpoint /v1/completions \
    --dataset-name random --random-input-len $ISL --random-output-len 1024 \
    --ignore-eos --num-prompts $N --max-concurrency $C --seed 0 --temperature $TEMP \
    --percentile-metrics ttft,tpot,itl,e2el --metric-percentiles 50,90,99 \
    --save-result --result-dir bench_hy4 \
    --result-filename t${TEMP}_isl${ISL}_c${C}${TAG}.json > $LOG 2>&1
  grep -E 'Output token throughput|Median TPOT|Median TTFT' $LOG | awk '{print $NF}' | tr '\n' ' '; echo
  A=$(dfly/accept.sh); [ -n "$A" ] && python3 -I dfly/accept_diff.py "$B" "$A" 2>/dev/null
done
echo BENCH_DONE
