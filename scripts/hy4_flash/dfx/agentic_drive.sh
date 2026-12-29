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

# Agentic replay (agentic_replay.py) of the Claude Code sessions that fit 131,072 tokens,
# with the final DFly configuration without the second path: prefix caching off, then on.
# Each server first replays 8 turns of 3 sessions one at a time (greedy, 128 tokens) for the
# output comparison, then sweeps concurrency 1 to 32 for 600 s a point; the caching run
# resets the prefix cache before each.
# shellcheck source=/dev/null
. "$(dirname "${BASH_SOURCE[0]}")/../kit_env.sh"
# No second path: it runs only up to 4,096-token contexts, below every replayed prompt, and a
# 131,072-token server with it halted the TPU in its precompile.
export HY4_SETTINGS='{"profile": "chat", "dfly_weights": "'"$HY4_KIT"'/dfx/corr/serve7.safetensors", "debug": {"dfly_tree": false, "sequence_parallel": false}}'
FINAL="VLLM_SERVER_DEV_MODE=1"
K7='{"method": "dfly", "num_speculative_tokens": 7}'
COMMON="--max-model-len 131072 --max-num-seqs 64 --enable-prompt-tokens-details"
export CONCS="${CONCS:-1 2 4 8 16 32}"
SERVE_ARGS="$COMMON --no-enable-prefix-caching" TAG=AGOFF SPEC="$K7" dfx/session.sh AGOFF "$FINAL" dfx/agentic_cmds.sh
SERVE_ARGS="$COMMON --enable-prefix-caching" TAG=AGON RESET=--reset-cache SPEC="$K7" dfx/session.sh AGON "$FINAL" dfx/agentic_cmds.sh
cd "$HY4_KIT" && python3 -I dfx/agentic_replay.py --compare bench_hy4/agentic_AGOFF/check.json bench_hy4/agentic_AGON/check.json
