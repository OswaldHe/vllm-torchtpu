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

# Gate confirmation: tasks_fresh2 c1 (4 tasks, 100 prompts, 1,024 tokens), then sonnet seed-7 slices at 8k and 32k
# (8 prompts each, 512 output tokens), c1.
. "$(dirname "${BASH_SOURCE[0]}")/../kit_env.sh"
cd $HY4_KIT
python -I dfx/client.py ${TAG}c1 --conc 1 --task-dir tasks_fresh2 --warmup-file dfx/tasks_fresh2/warm.jsonl \
  --n 100 --max-tokens 1024 --tasks code2,summ2,trans2,reason2 > $RUN/client_c1.log 2>&1
for isl in 8192 32768; do
  vllm bench serve --backend vllm --model tencent/Hy4-flash-FP8 --base-url http://localhost:8000 \
    --endpoint /v1/completions --temperature 0 --seed 0 --dataset-name custom --skip-chat-template \
    --dataset-path data/sonnet/sonnet_isl${isl}_osl1024_seed7.jsonl --custom-output-len 512 --ignore-eos \
    --num-prompts 8 --max-concurrency 1 --percentile-metrics ttft,tpot,itl,e2el \
    --save-result --result-dir $RUN --result-filename sonnet7_isl${isl}.json > $RUN/sonnet7_isl${isl}.log 2>&1
done
