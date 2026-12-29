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

# Usage: bench_sweep.sh TAG
# vllm bench serve against localhost:8000: sonnet slices (raw text, no chat template, ignore EOS) at
# ISL 1k/8k/16k/32k x 1,024 output over a concurrency sweep (the Pareto points), then Spec-Bench
# (512 output tokens, no_think, dfly/bench_specbench.sh) at c1 and c32. Greedy. Results: bench_hy4/sweep_TAG/*.json.
# SPEC_PROMPTS sets the Spec-Bench request count above concurrency 1 (default 480, the whole set;
# a larger count repeats the prompts).
# shellcheck source=/dev/null
. "$(dirname "${BASH_SOURCE[0]}")/kit_env.sh"
cd "$(dirname "$(realpath "$0")")" || exit 1
# shellcheck source=/dev/null
source "$VLLM_VENV/bin/activate"
TAG=$1; OUT=bench_hy4/sweep_$TAG; mkdir -p "$OUT" logs
common=(--backend vllm --model tencent/Hy4-flash-FP8 --base-url http://localhost:8000
  --endpoint /v1/completions --temperature 0 --seed 0
  --percentile-metrics "ttft,tpot,itl,e2el" --metric-percentiles "50,90,99" --save-result --result-dir "$OUT")
run() {  # ISL CONC
  local isl=$1 c=$2 n=$(( $2 * 4 < 16 ? 16 : $2 * 4 ))
  vllm bench serve "${common[@]}" --dataset-name custom --skip-chat-template \
    --dataset-path "data/sonnet/sonnet_isl${isl}_osl1024.jsonl" --custom-output-len 1024 --ignore-eos \
    --num-prompts "$n" --max-concurrency "$c" --result-filename "sonnet_isl${isl}_c${c}.json" \
    > "logs/sweep_${TAG}_sonnet_isl${isl}_c${c}.log" 2>&1
  echo "$(date +%H:%M) sonnet isl $isl c $c: $(grep -E 'Output token throughput' "logs/sweep_${TAG}_sonnet_isl${isl}_c${c}.log")"
}
# C1ONLY=1 runs only the concurrency-1 points (and Spec-Bench c1, thinking c1).
# L1, L8, L16, L32 (sonnet 1k / 8k / 16k / 32k), LS (Spec-Bench) and LT
# (thinking) set a row's concurrencies when given; an empty one skips the row.
if [ -n "$C1ONLY" ]; then D1=1; D8=1; D16=1; D32=1; DS="1"; DT="1"
else D1="1 2 4 8 16 32 64"; D8="1 2 4 8 16 32"; D16="1 2 4 8 16"; D32="1 2 4 8"; DS="1 32"; DT="1 8"; fi
L1=${L1-$D1}; L8=${L8-$D8}; L16=${L16-$D16}; L32=${L32-$D32}; LS=${LS-$DS}; LT=${LT-$DT}
for c in $L1; do run 1024 "$c"; done
for c in $L8; do run 8192 "$c"; done
for c in $L16; do run 16384 "$c"; done
for c in $L32; do run 32768 "$c"; done
for c in $LS; do
  dfly/bench_specbench.sh "$c" $(( c == 1 ? 80 : ${SPEC_PROMPTS:-480} )) "sweep_$TAG" > "logs/sweep_${TAG}_specbench_c${c}.log" 2>&1
done
echo "$(date +%H:%M) specbench done"
# Reasoning with thinking on: Spec-Bench math_reasoning, reasoning_effort high, up to 4,096 tokens.
for c in $LT; do
  vllm bench serve "${common[@]}" --dataset-name spec_bench \
    --dataset-path data/spec_bench_dl/question.jsonl --spec-bench-category math_reasoning \
    --spec-bench-output-len 4096 --chat-template-kwargs '{"reasoning_effort":"high"}' \
    --num-prompts $(( c == 1 ? 30 : 80 )) --max-concurrency "$c" --result-filename "think_math_c${c}.json" \
    > "logs/sweep_${TAG}_think_math_c${c}.log" 2>&1
  echo "$(date +%H:%M) thinking math c $c: $(grep -E 'Output token throughput' "logs/sweep_${TAG}_think_math_c${c}.log")"
done
echo "$(date +%H:%M) SWEEP_DONE"
