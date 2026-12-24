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

# Dev: tasks_val c1 (5 tasks), then sonnet c1 at 1k, 8k and 32k (8 prompts, 512 output tokens each).
W="--task-dir tasks_val --n 20 --max-tokens 512 --tasks code,codenr,json,math,write"
python -I dfx/client.py ${TAG}c1 --conc 1 $W > $RUN/client_c1.log 2>&1
for isl in 1024 8192 32768; do
  vllm bench serve --backend vllm --model tencent/Hy4-flash-FP8 --base-url http://localhost:8000 \
    --endpoint /v1/completions --temperature 0 --seed 0 --dataset-name custom --skip-chat-template \
    --dataset-path data/sonnet/sonnet_isl${isl}_osl1024.jsonl --custom-output-len 512 --ignore-eos \
    --num-prompts 8 --max-concurrency 1 --percentile-metrics ttft,tpot,itl,e2el \
    --save-result --result-dir $RUN --result-filename sonnet_isl${isl}.json > $RUN/sonnet_isl${isl}.log 2>&1
done
