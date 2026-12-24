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

# Usage: sc2/ablate.sh NAME "ENV=VALUE ..." [NAME "ENV=VALUE ..."]...
# Per pair: serve this tree with the env overrides, wait for /health, run the
# greedy matrix (bench_t.sh NAME) and a profiled c1 32k run, stop the server.
. "$(dirname "${BASH_SOURCE[0]}")/../kit_env.sh"
cd $HY4_KIT
SPEC='{"method": "dfly", "num_speculative_tokens": 5}'
ADD='{"phased_profiler_decode_only_kv_len_threshold": 1100, "phased_profiler_prefill_only_kv_len_threshold": 24576}'
while [ $# -ge 2 ]; do
  NAME=$1; ENVS=$2; shift 2
  RUN=sc2/runs/$NAME; mkdir -p $RUN
  env $ENVS sc2/serve.sh $RUN --speculative-config "$SPEC" --additional-config "$ADD" > $RUN.nohup 2>&1 &
  PID=$!
  echo "$NAME pid $PID ($ENVS)"
  ok=0
  for i in $(seq 1 160); do
    sleep 15
    kill -0 $PID 2>/dev/null || break
    [ "$(curl -s -m 5 -o /dev/null -w '%{http_code}' localhost:8000/health)" = 200 ] && { ok=1; break; }
  done
  if [ $ok = 1 ]; then
    sc2/bench_t.sh $NAME > $RUN/bench_t0.log 2>&1
    sc2/prof.sh $RUN c1_32k 32768 1 1 256 0 2 > /dev/null 2>&1
    echo "$NAME done"
  else
    echo "$NAME failed to start"
  fi
  kill $PID 2>/dev/null
  for i in $(seq 1 60); do sleep 3; kill -0 $PID 2>/dev/null || break; done
done
echo ABLATE_DONE
