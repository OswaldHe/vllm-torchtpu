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

# Copy-kernel HBM fix: tasks_fresh4 c1 (40 a task) and c8 (100 a task); with TREE set, tasks_fresh3 c8 too (vs QYA / QYL).
. "$(dirname "${BASH_SOURCE[0]}")/../kit_env.sh"
cd $HY4_KIT
W="--task-dir tasks_fresh4 --warmup-file dfx/tasks_fresh4/warm.jsonl --max-tokens 1024 --tasks code4,summ4,trans4,reason4"
python -I dfx/client.py ${TAG}c1 --conc 1 --n 40 $W > $RUN/client_c1.log 2>&1
python -I dfx/client.py ${TAG}c8 --conc 8 --n 100 $W > $RUN/client_c8.log 2>&1
if [ -n "$F3" ]; then
  W3="--task-dir tasks_fresh3 --warmup-file dfx/tasks_fresh3/warm.jsonl --max-tokens 1024 --tasks code3,summ3,trans3,reason3"
  python -I dfx/client.py ${F3}c8 --conc 8 --n 100 $W3 > $RUN/client_f3c8.log 2>&1
fi
# Long-context baseline for the SparseCore-compaction tree test: seed-11 sonnet slices, c1, texts saved.
bench() {  # ISL OUT
  vllm bench serve --backend vllm --model tencent/Hy4-flash-FP8 --base-url http://localhost:8000 \
    --endpoint /v1/completions --temperature 0 --seed 0 --dataset-name custom --skip-chat-template \
    --dataset-path data/sonnet/sonnet_isl$1_osl1024_seed11.jsonl --custom-output-len $2 --ignore-eos \
    --num-prompts 8 --max-concurrency 1 --percentile-metrics ttft,tpot,itl,e2el --save-detailed \
    --save-result --result-dir $RUN --result-filename sonnet11_isl$1.json > $RUN/sonnet11_isl$1.log 2>&1
}
bench 3584 1024
for isl in 8192 16384 32768; do bench $isl 512; done
