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

# Against this session's server: the output-comparison replay, then the concurrency sweep
# (CONCS, DUR seconds a point, default 600). RESET=--reset-cache empties the prefix cache
# before each run, CHECK_ARGS adds check-mode flags, COMPARE_WITH compares the check's
# outputs with a file, SKIP_CHECK=1 skips the check, and REPLAY_ARGS adds sweep flags (the
# agent revenue runs: "--warm-start 128 --own-replies").
# shellcheck source=/dev/null
. "$(dirname "${BASH_SOURCE[0]}")/../kit_env.sh"
cd "$HY4_KIT" || exit 1
R=bench_hy4/agentic_$TAG; mkdir -p "$R"
P=(python3 -I dfx/agentic_replay.py --traces data/agentx/traces.jsonl --pool data/agentx/vllm034_py.u32 --max-context 131072)
if [ -z "$SKIP_CHECK" ]; then
  # RESET is one flag or empty, and CHECK_ARGS is a list of words: both stay unquoted.
  # shellcheck disable=SC2086
  "${P[@]}" $RESET $CHECK_ARGS --check-sessions 3 --check-turns 8 --out "$R/check.json" > "$R/check.log" 2>&1
  echo "$(date +%H:%M) $TAG check: $(tail -n 3 "$R/check.log" | tr '\n' ' ')" >> "$RUN/agentic.log"
  if [ -n "$COMPARE_WITH" ]; then
    "${P[@]}" --compare "$COMPARE_WITH" "$R/check.json" >> "$RUN/agentic.log" 2>&1
  fi
fi
for c in $CONCS; do
  # RESET is one flag or empty, and REPLAY_ARGS is a list of words: both stay unquoted.
  # shellcheck disable=SC2086
  "${P[@]}" $RESET $REPLAY_ARGS --concurrency "$c" --duration "${DUR:-600}" --out "$R/c$c.json" > "$R/c$c.log" 2>&1
  echo "$(date +%H:%M) $TAG c$c: $(python3 -c "import json,sys; d=json.load(open(sys.argv[1])); print({k: d[k] for k in ('completed','failed','median_ttft_ms','median_tpot_ms','output_throughput','total_token_throughput','prefix_cache_hit_rate','external_hit_rate','first_turns_unwarmed','first_turns_missed') if k in d})" "$R/c$c.json" 2>&1)" >> "$RUN/agentic.log"
done
