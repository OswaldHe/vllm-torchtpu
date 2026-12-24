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

# Context-limit confirmation: tasks_fresh2 (40 prompts a task, c1) for output identity, then sonnet seed-11 slices at
# c1: 3.5k prompts with 1,024 output tokens (they cross 4,096 tokens; texts saved), and 8k, 16k, 32k (512 tokens).
. "$(dirname "${BASH_SOURCE[0]}")/../kit_env.sh"
cd $HY4_KIT
python -I dfx/client.py ${TAG}c1 --conc 1 --task-dir tasks_fresh2 --warmup-file dfx/tasks_fresh2/warm.jsonl \
  --n 40 --max-tokens 1024 --tasks code2,summ2,trans2,reason2 > $RUN/client_c1.log 2>&1
bench() {  # ISL OUT
  vllm bench serve --backend vllm --model tencent/Hy4-flash-FP8 --base-url http://localhost:8000 \
    --endpoint /v1/completions --temperature 0 --seed 0 --dataset-name custom --skip-chat-template \
    --dataset-path data/sonnet/sonnet_isl$1_osl1024_seed11.jsonl --custom-output-len $2 --ignore-eos \
    --num-prompts 8 --max-concurrency 1 --percentile-metrics ttft,tpot,itl,e2el --save-detailed \
    --save-result --result-dir $RUN --result-filename sonnet11_isl$1.json > $RUN/sonnet11_isl$1.log 2>&1
}
bench 3584 1024
for isl in 8192 16384 32768; do bench $isl 512; done
