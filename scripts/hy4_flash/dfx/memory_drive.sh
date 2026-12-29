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
# The drafter's optional token memory on prompts whose answer repeats the
# prompt (HumanEval 100-163), at concurrency 1 and 8: thirteen draft tokens
# with the memory (MEM13), seven draft tokens without it (SKIP7), and the
# plain five-draft configuration (PLAIN5). The first two skip unlikely drafts
# and run without the second path and without sequence parallelism, as the
# report's measurement did. Then the paired TPOT ratios against PLAIN5.
# shellcheck source=/dev/null
. "$(dirname "${BASH_SOURCE[0]}")/../kit_env.sh"
DEBUG='"debug": {"dfly_tree": false, "sequence_parallel": false}'
HY4_SETTINGS='{"profile": "chat", "dfly_memory": true, '"$DEBUG"'}' TAG=MEM13 \
  SPEC='{"method": "dfly", "num_speculative_tokens": 13}' \
  dfx/session.sh MEM13 "" dfx/he_cmds.sh
HY4_SETTINGS='{"profile": "chat", '"$DEBUG"'}' TAG=SKIP7 \
  SPEC='{"method": "dfly", "num_speculative_tokens": 7}' \
  dfx/session.sh SKIP7 "" dfx/he_cmds.sh
TAG=PLAIN5 dfx/session.sh PLAIN5 "" dfx/he_cmds.sh
cd "$HY4_KIT/dfx" || exit 1
for new in SKIP7 MEM13; do
  for c in c1 c8; do
    "$VLLM_VENV/bin/python" -I pairscore.py PLAIN5 "$new" --conc "$c" --tasks code
  done
done
