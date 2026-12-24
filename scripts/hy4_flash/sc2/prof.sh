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

# Usage: sc2/prof.sh RUN_DIR NAME ISL CONC PROMPTS [OUT] [TEMP] [SEED]
# One profiled greedy `vllm bench serve` against the server on :8000; the
# phased profiler's captures move to RUN_DIR/prof/NAME_*.
. "$(dirname "${BASH_SOURCE[0]}")/../kit_env.sh"
set -e
cd $HY4_KIT
source $VLLM_VENV/bin/activate
RUN=$1; NAME=$2; ISL=$3; C=$4; N=$5; OUT=${6:-256}; TEMP=${7:-0}; SEED=${8:-1}
curl -s -X POST localhost:8000/start_profile >/dev/null
vllm bench serve --backend vllm --model tencent/Hy4-flash-FP8 --base-url http://localhost:8000 \
  --endpoint /v1/completions --dataset-name random --random-input-len $ISL --random-output-len $OUT \
  --ignore-eos --num-prompts $N --max-concurrency $C --seed $SEED --temperature $TEMP > $RUN/prof_$NAME.log 2>&1
curl -s -X POST localhost:8000/stop_profile >/dev/null
sleep 60
for d in $RUN/prof/*; do
  b=$(basename $d)
  case $b in *_*_*) ;; decode_only|prefill_only|prefill_heavy|balanced|decode_heavy) mv $d $RUN/prof/${NAME}_$b ;; esac
done
ls $RUN/prof
