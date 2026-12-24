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

# c8 decode profile on sonnet 1k prompts (KV passes the 1,100-token profiler threshold), 256 output tokens.
. "$(dirname "${BASH_SOURCE[0]}")/../kit_env.sh"
cd $HY4_KIT
curl -s -X POST localhost:8000/start_profile >/dev/null
vllm bench serve --backend vllm --model tencent/Hy4-flash-FP8 --base-url http://localhost:8000 \
  --endpoint /v1/completions --temperature 0 --seed 0 --dataset-name custom --skip-chat-template \
  --dataset-path data/sonnet/sonnet_isl1024_osl1024.jsonl --custom-output-len 256 --ignore-eos \
  --num-prompts 32 --max-concurrency 8 > $RUN/prof_c8.log 2>&1
curl -s -X POST localhost:8000/stop_profile >/dev/null
sleep 120
ls -R $RUN/prof > $RUN/prof_list.txt
