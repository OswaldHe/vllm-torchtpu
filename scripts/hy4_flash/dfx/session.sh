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

# Usage: dfx/session.sh NAME "ENV=..." CMDFILE
# Serves the main tree (or SRC=...) with DFly and the sc2 flags, waits for
# /health, runs the commands in CMDFILE (bash, with $RUN set), then stops it.
# shellcheck source=/dev/null
. "$(dirname "${BASH_SOURCE[0]}")/../kit_env.sh"
cd "$HY4_KIT" || exit 1
# shellcheck source=/dev/null
source "$VLLM_VENV/bin/activate"
NAME=$1; ENVS=$2; CMDS=$3
SPEC=${SPEC:-'{"method": "dfly", "num_speculative_tokens": 5}'}
ADD=${PROFADD:-'{"phased_profiler_decode_only_kv_len_threshold": 1100, "phased_profiler_prefill_only_kv_len_threshold": 24576}'}
RUN=dfx/runs/$NAME; mkdir -p "$RUN"
# SPEC=none serves without speculation (the reference outputs).
if [ "$SPEC" = none ]; then SPECARGS=(); else SPECARGS=(--speculative-config "$SPEC"); fi
# SERVE_ARGS adds vllm serve flags, which override the ones sc2/serve.sh sets.
# ENVS (NAME=VALUE words) and SERVE_ARGS (flags) are lists of words, so they stay unquoted.
# shellcheck disable=SC2086
env HY4_ADDITIONAL_CONFIG="$ADD" $ENVS sc2/serve.sh "$RUN" "${SPECARGS[@]}" $SERVE_ARGS > "$RUN.nohup" 2>&1 &
PID=$!
echo "$(date +%H:%M) $NAME pid $PID ($ENVS)"
ok=0
for _ in $(seq 1 240); do
  sleep 15
  kill -0 $PID 2>/dev/null || { echo "$NAME died"; break; }
  [ "$(curl -s -m 5 -o /dev/null -w '%{http_code}' localhost:8000/health)" = 200 ] && { echo "$(date +%H:%M) $NAME up"; ok=1; break; }
done
if [ $ok = 1 ]; then
  export RUN
  bash "$CMDS"
  echo "$(date +%H:%M) $NAME done"
fi
kill $PID 2>/dev/null
for _ in $(seq 1 60); do sleep 3; kill -0 $PID 2>/dev/null || break; done
echo "$(date +%H:%M) ${NAME}_DONE"
