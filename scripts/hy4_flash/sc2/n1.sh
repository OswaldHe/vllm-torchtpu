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

# Usage: sc2/n1.sh
# The worktree $HOME/hy4_exp (early-exit select, verify blocks sized to
# the program, compaction from 32 tokens): N1 as built, N1m0 with compaction in
# every program again. Also the U-MATH second judge pass over FIN's answers.
. "$(dirname "${BASH_SOURCE[0]}")/../kit_env.sh"
cd $HY4_KIT
source $VLLM_VENV/bin/activate
SPEC='{"method": "dfly", "num_speculative_tokens": 5}'
ADD='{"phased_profiler_decode_only_kv_len_threshold": 1100, "phased_profiler_prefill_only_kv_len_threshold": 24576}'
SRCW=SRC=$HOME/hy4_exp/src

up() {  # up NAME ENVS: serve and wait for /health; sets PID; returns 1 on failure
  RUN=sc2/runs/$1; mkdir -p $RUN
  env $2 sc2/serve.sh $RUN --speculative-config "$SPEC" --additional-config "$ADD" > $RUN.nohup 2>&1 &
  PID=$!
  echo "$(date +%H:%M) $1 pid $PID ($2)"
  for i in $(seq 1 200); do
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
C2=("16384 2 6" "32768 2 6")

if up N1 "$SRCW"; then
  CHAT_EXTRA='{"chat_template_kwargs": {"reasoning_effort": "no_think"}}' python -I smoke_test.py > $RUN/smoke.log 2>&1
  sc2/bench_t.sh N1 > $RUN/bench_t0.log 2>&1
  sc2/bench_t.sh N1 "${C2[@]}" > $RUN/bench_t0_c2.log 2>&1
  sc2/prof.sh $RUN c1_32k 32768 1 1 256 > /dev/null 2>&1
  sc2/prof.sh $RUN v1k_c1 1024 1 2 256 > /dev/null 2>&1
  sc2/prof.sh $RUN v32k_c8 32768 8 8 256 > /dev/null 2>&1
  EVAL_OUT=$PWD/sc2/runs/FIN/evals python -I umath_rejudge.py > sc2/runs/FIN/evals/umath_rejudge.log 2>&1
  mkdir -p $RUN/evals
  EVAL_OUT=$PWD/$RUN/evals python -I evals.py arc --concurrency 64 > $RUN/evals/arc.log 2>&1
  echo "$(date +%H:%M) N1 done"
fi
down

if up N1m0 "$SRCW TPU_HY4_DSA_SC_COMPACT_MIN_TOKENS=0"; then
  sc2/bench_t.sh N1m0 "1024 1 6" "8192 1 4" "16384 1 3" "32768 1 3" "${C2[@]}" > $RUN/bench_t0.log 2>&1
  sc2/prof.sh $RUN c1_32k 32768 1 1 256 > /dev/null 2>&1
  sc2/prof.sh $RUN v1k_c1 1024 1 2 256 > /dev/null 2>&1
fi
down
echo "$(date +%H:%M) N1_DONE"
