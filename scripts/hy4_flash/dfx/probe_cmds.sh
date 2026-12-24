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

# The probe's runs against this session's server, the prefix cache emptied before each:
# greedy outputs at concurrency 1 on four standard tasks (40 prompts each, 1,024 tokens), the
# smoke test, sonnet 1k / 1k at c1, c8 and c64 and 8k / 1k at c1 and c32 (bench_sweep.sh), and
# the agentic replay's output check and its sessions at c1 and c4 for 300 s each, then two
# short profiles.
. "$(dirname "${BASH_SOURCE[0]}")/../kit_env.sh"
cd $HY4_KIT
reset() { curl -sS -X POST localhost:8000/reset_prefix_cache -o /dev/null -w "reset %{http_code}\n" >> $RUN/probe.log; }
W="--task-dir tasks_fresh5 --warmup-file dfx/tasks_fresh5/warm.jsonl --max-tokens 1024 --tasks code5,summ5,trans5,reason5"
reset
python -I dfx/client.py ${TAG}c1 --conc 1 --n 40 $W > $RUN/client_c1.log 2>&1
CHAT_EXTRA='{"chat_template_kwargs": {"reasoning_effort": "no_think"}}' python -I smoke_test.py > $RUN/smoke.log 2>&1
echo "$(date +%H:%M) smoke exit $?" >> $RUN/probe.log
for point in "1024 1" "1024 8" "1024 64" "8192 1" "8192 32"; do
  set -- $point
  reset
  if [ "$1" = 1024 ]; then L1=$2 L8=""; else L1="" L8=$2; fi
  L1=$L1 L8=$L8 L16="" L32="" LS="" LT="" bash bench_sweep.sh $TAG >> $RUN/sweep.log 2>&1
done
R=bench_hy4/agentic_$TAG; mkdir -p $R
KEEP=(python3 -I dfx/agentic_replay.py --traces data/agentx/traces.jsonl --pool data/agentx/vllm034_py.u32 --max-context 131072)
P=("${KEEP[@]}" --reset-cache)
"${P[@]}" --check-sessions 3 --check-turns 8 --out $R/check.json > $R/check.log 2>&1
# The same turns in batches of 4 identical copies (32 tokens a step, as concurrency 4 runs).
"${P[@]}" --check-sessions 3 --check-turns 8 --check-copies 4 --out $R/check_x4.json > $R/check_x4.log 2>&1
for c in 1 4; do
  "${P[@]}" --concurrency $c --duration 300 --out $R/c$c.json > $R/c$c.log 2>&1
done
# Profiles (the phased profiler keeps 8 steps each, in $RUN/prof): decode at 1k context, and a
# cache-hit turn of about 70k tokens with its decode (the session's previous turn warms the cache).
prof() { curl -sS -X POST localhost:8000/$1 -H "Content-Type: application/json" ${2:+-d "$2"} >> $RUN/probe.log; echo >> $RUN/probe.log; }
reset
prof start_profile '{"profile_prefix": "c1_1k"}'
vllm bench serve --backend vllm --model tencent/Hy4-flash-FP8 --base-url http://localhost:8000 \
  --endpoint /v1/completions --dataset-name custom --skip-chat-template --temperature 0 \
  --dataset-path data/sonnet/sonnet_isl1024_osl1024.jsonl --custom-output-len 256 --ignore-eos \
  --num-prompts 2 --max-concurrency 1 > $RUN/prof_c1_1k.log 2>&1
prof stop_profile
"${P[@]}" --check-sessions 1 --check-turns 1 --check-max-tokens 16 --out $R/prof_warm.json > $R/prof_warm.log 2>&1
prof start_profile '{"profile_prefix": "c1_70k_hit"}'
"${KEEP[@]}" --check-sessions 1 --check-turns 2 --check-max-tokens 256 --out $R/prof_hit.json > $R/prof_hit.log 2>&1
prof stop_profile
echo "$(date +%H:%M) probe done" >> $RUN/probe.log
