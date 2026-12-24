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

# Is compaction in 16-token programs correct without the tree? Seed-11 sonnet 16k and 32k, c1, texts saved (vs QZ0).
. "$(dirname "${BASH_SOURCE[0]}")/../kit_env.sh"
cd $HY4_KIT
for isl in 16384 32768; do
  vllm bench serve --backend vllm --model tencent/Hy4-flash-FP8 --base-url http://localhost:8000 \
    --endpoint /v1/completions --temperature 0 --seed 0 --dataset-name custom --skip-chat-template \
    --dataset-path data/sonnet/sonnet_isl${isl}_osl1024_seed11.jsonl --custom-output-len 512 --ignore-eos \
    --num-prompts 8 --max-concurrency 1 --percentile-metrics ttft,tpot,itl,e2el --save-detailed \
    --save-result --result-dir $RUN --result-filename sonnet11_isl${isl}.json > $RUN/sonnet11_isl${isl}.log 2>&1
done
