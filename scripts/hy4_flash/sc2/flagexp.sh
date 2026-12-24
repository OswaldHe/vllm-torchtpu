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

# Usage: sc2/flagexp.sh NAME "EXTRA LIBTPU FLAGS" ["ENV=VALUE ..."]
# Serve this tree with the SC overlap flag plus EXTRA flags; profile a 1k c32
# run (prefill-heavy and decode steps) and c1 32k, then the greedy matrix.
. "$(dirname "${BASH_SOURCE[0]}")/../kit_env.sh"
cd $HY4_KIT
source $VLLM_VENV/bin/activate
NAME=$1; FLAGS=$2; ENVS=$3
RUN=sc2/runs/$NAME; mkdir -p $RUN
SPEC='{"method": "dfly", "num_speculative_tokens": 5}'
ADD='{"phased_profiler_decode_only_kv_len_threshold": 1100, "phased_profiler_prefill_only_kv_len_threshold": 24576}'
env $ENVS LIBTPU_INIT_ARGS="--xla_tpu_rerun_latency_hiding_scheduler_post_sc_assignment=true $FLAGS" \
  sc2/serve.sh $RUN --speculative-config "$SPEC" --additional-config "$ADD" > $RUN.nohup 2>&1 &
PID=$!; echo $PID > $RUN.pid
echo "$(date +%H:%M) $NAME pid $PID"
for i in $(seq 1 160); do
  sleep 15
  kill -0 $PID 2>/dev/null || { echo "$NAME died"; exit 1; }
  [ "$(curl -s -m 5 -o /dev/null -w '%{http_code}' localhost:8000/health)" = 200 ] && break
done
echo "$(date +%H:%M) $NAME up"
CHAT_EXTRA='{"chat_template_kwargs": {"reasoning_effort": "no_think"}}' python -I smoke_test.py > $RUN/smoke.log 2>&1
tail -1 $RUN/smoke.log
sc2/prof.sh $RUN v1k_c32 1024 32 32 256 > /dev/null 2>&1
sc2/prof.sh $RUN c1_32k 32768 1 1 256 > /dev/null 2>&1
sc2/bench_t.sh $NAME > $RUN/bench_t0.log 2>&1
echo "$(date +%H:%M) $NAME measured (server left running)"
