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

# Profiled sessions against the server on :8000. Usage: capture.sh RUN_DIR
. "$(dirname "${BASH_SOURCE[0]}")/../kit_env.sh"
RUN=$(realpath "$1")
cd "$RUN" || exit 1
export PATH=$VLLM_VENV/bin:$PATH
R="vllm bench serve --backend vllm --model tencent/Hy4-flash-FP8 --base-url http://localhost:8000 --endpoint /v1/completions --dataset-name random --ignore-eos"
S="vllm bench serve --backend vllm --model tencent/Hy4-flash-FP8 --base-url http://localhost:8000 --endpoint /v1/completions --dataset-name spec_bench --dataset-path $HY4_KIT/data/spec_bench_dl/question.jsonl --chat-template-kwargs {\"reasoning_effort\":\"no_think\"} --temperature 0"
$R --seed 2 --random-input-len 1024 --random-output-len 16 --num-prompts 64 --max-concurrency 64 > warm1.log 2>&1
$S --seed 2 --spec-bench-output-len 64 --num-prompts 64 --max-concurrency 64 > warm2.log 2>&1
grep -h "Successful" warm1.log warm2.log
session() {
  name=$1; shift
  curl -s -X POST http://localhost:8000/start_profile -H "Content-Type: application/json" -d "{\"profile_prefix\": \"$name\"}"
  "$@" > "bench_$name.log" 2>&1
  curl -s -X POST http://localhost:8000/stop_profile; echo
  grep -E "Successful|Median TPOT|Median TTFT|Acceptance length" "bench_$name.log" | tr -s ' ' | paste -sd' '
}
session sb_c1 $S --seed 3 --spec-bench-output-len 256 --num-prompts 2 --max-concurrency 1
session sb_c64 $S --seed 3 --spec-bench-output-len 256 --num-prompts 64 --max-concurrency 64
session c64_1k $R --seed 3 --random-input-len 1024 --random-output-len 256 --num-prompts 64 --max-concurrency 64
sleep 30
find prof -name "*.xplane.pb" | sed 's|/rank[0-9]_.*||' | sort | uniq -c
