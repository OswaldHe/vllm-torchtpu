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

# Usage: sc2/chain.sh
# The remaining server sessions, one after another: ablations (greedy matrix +
# c1 32k profile), baseline B0 (temperature-0.9 matrix + Spec-Bench), and the
# final tree FIN (greedy matrix, profiles, accuracy evals).
. "$(dirname "${BASH_SOURCE[0]}")/../kit_env.sh"
cd $HY4_KIT
source $VLLM_VENV/bin/activate
SPEC='{"method": "dfly", "num_speculative_tokens": 5}'
ADD='{"phased_profiler_decode_only_kv_len_threshold": 1100, "phased_profiler_prefill_only_kv_len_threshold": 24576}'

up() {  # up NAME ENVS: serve and wait for /health; sets PID; returns 1 on failure
  RUN=sc2/runs/$1; mkdir -p $RUN
  env $2 sc2/serve.sh $RUN --speculative-config "$SPEC" --additional-config "$ADD" > $RUN.nohup 2>&1 &
  PID=$!
  echo "$(date +%H:%M) $1 pid $PID ($2)"
  for i in $(seq 1 160); do
    sleep 15
    kill -0 $PID 2>/dev/null || { echo "$1 died"; return 1; }
    [ "$(curl -s -m 5 -o /dev/null -w '%{http_code}' localhost:8000/health)" = 200 ] && { echo "$(date +%H:%M) $1 up"; return 0; }
  done
  echo "$1 timed out"; return 1
}
down() {
  kill $PID 2>/dev/null
  for i in $(seq 1 60); do sleep 3; kill -0 $PID 2>/dev/null || break; done
}

for spec in "X_c0 TPU_HY4_DSA_SC_COMPACT=0" "X_c1 TPU_HY4_DSA_SC_COMPACT=1" "X_s0 TPU_HY4_INDEXPOOL_SC_SHARE=0"; do
  set -- $spec
  if up $1 "$2"; then
    sc2/bench_t.sh $1 > $RUN/bench_t0.log 2>&1
    sc2/prof.sh $RUN c1_32k 32768 1 1 256 > /dev/null 2>&1
  fi
  down
done

if up B0 "SRC=$HOME/hy4_base/src"; then
  sc2/bench.sh B0 > $RUN/bench.log 2>&1
  dfly/bench_specbench.sh 1 80 B0 > $RUN/specbench_c1.log 2>&1
  dfly/bench_specbench.sh 32 480 B0 > $RUN/specbench_c32.log 2>&1
  dfly/bench_specbench.sh 32 480 B0t9 512 0.9 > $RUN/specbench_c32_t9.log 2>&1
fi
down

if up FIN ""; then
  CHAT_EXTRA='{"chat_template_kwargs": {"reasoning_effort": "no_think"}}' python -I smoke_test.py > $RUN/smoke.log 2>&1
  sc2/bench_t.sh FIN > $RUN/bench_t0.log 2>&1
  sc2/prof.sh $RUN c1_32k 32768 1 1 256 > /dev/null 2>&1
  sc2/prof.sh $RUN v1k_c1 1024 1 2 256 > /dev/null 2>&1
  sc2/prof.sh $RUN v32k_c8 32768 8 8 256 > /dev/null 2>&1
  mkdir -p $RUN/evals
  for t in arc umath mmlu_pro; do
    EVAL_OUT=$PWD/$RUN/evals python -I evals.py $t --concurrency 64 > $RUN/evals/$t.log 2>&1
  done
fi
down
echo "$(date +%H:%M) CHAIN_DONE"
