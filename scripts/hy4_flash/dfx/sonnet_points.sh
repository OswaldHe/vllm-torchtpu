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
# Sonnet 1k / 1k points (bench_sweep.sh's rows, 4 requests per slot) on one DFly server:
# K drafts (default 7) with adaptive skipping and the retrained correction, at CONCS
# (default "32 64 96 128"; CONCS= skips them), and Spec-Bench at SPEC_CONCS (default none;
# SPEC_PROMPTS requests above concurrency 1, default 480). SERVE_EXTRA adds vllm serve flags, ENV_EXTRA environment
# variables, SCHEDULE a num_speculative_tokens_per_batch_size list. PROFILE_CONC=N then
# profiles 8 steps (the phased profiler's) at concurrency N into $RUN/prof/cN. CHECK=1
# first saves 16 greedy outputs of 256 tokens at concurrency 1 ($RUN/check_c1.json), for
# dfx/same_outputs.py: batched outputs change with the batch, so compare them alone.
# AFTER runs one more command while the server is up (from $HY4_KIT, with $RUN set).
# Usage: sonnet_points.sh TAG   (results: bench_hy4/sweep_TAG; SRC=DIR serves another tree)
# The 2,048-token step test: SERVE_EXTRA="--max-num-batched-tokens 2048
# --gpu-memory-utilization 0.85" CONCS="64 128 256" sonnet_points.sh BS_2k.
# shellcheck source=/dev/null
. "$(dirname "${BASH_SOURCE[0]}")/../kit_env.sh"
TAG=$1; K=${K:-7}
export HY4_MODE=${HY4_MODE:-chat}
SPEC="{\"method\": \"dfly\", \"num_speculative_tokens\": $K${SCHEDULE:+, \"num_speculative_tokens_per_batch_size\": $SCHEDULE}}"
mkdir -p "$HY4_KIT/dfx/runs"
cat > "$HY4_KIT/dfx/runs/sonnet_points_$TAG.sh" <<CMDS
cd \$HY4_KIT
CMDS
if [ -n "$CHECK" ]; then
  cat >> "$HY4_KIT/dfx/runs/sonnet_points_$TAG.sh" <<CMDS
vllm bench serve --backend vllm --model tencent/Hy4-flash-FP8 --base-url http://localhost:8000 \\
  --endpoint /v1/completions --dataset-name custom --skip-chat-template --temperature 0 \\
  --dataset-path data/sonnet/sonnet_isl1024_osl1024.jsonl --custom-output-len 256 --ignore-eos \\
  --num-prompts 16 --max-concurrency 1 --save-result --save-detailed --result-dir \$RUN \\
  --result-filename check_c1.json > \$RUN/check_c1.log 2>&1
CMDS
fi
cat >> "$HY4_KIT/dfx/runs/sonnet_points_$TAG.sh" <<CMDS
L1="${CONCS-32 64 96 128}" L8="" L16="" L32="" LS="${SPEC_CONCS:-}" LT="" bash bench_sweep.sh \$TAG > \$RUN/sweep.log 2>&1
CMDS
if [ -n "$AFTER" ]; then
  echo "$AFTER" >> "$HY4_KIT/dfx/runs/sonnet_points_$TAG.sh"
fi
if [ -n "$PROFILE_CONC" ]; then
  cat >> "$HY4_KIT/dfx/runs/sonnet_points_$TAG.sh" <<CMDS
curl -sS -X POST localhost:8000/start_profile -H "Content-Type: application/json" -d '{"profile_prefix": "c$PROFILE_CONC"}' >> \$RUN/sweep.log
vllm bench serve --backend vllm --model tencent/Hy4-flash-FP8 --base-url http://localhost:8000 \\
  --endpoint /v1/completions --dataset-name custom --skip-chat-template --temperature 0 \\
  --dataset-path data/sonnet/sonnet_isl1024_osl1024.jsonl --custom-output-len 512 --ignore-eos \\
  --num-prompts $PROFILE_CONC --max-concurrency $PROFILE_CONC > \$RUN/prof_c$PROFILE_CONC.log 2>&1
curl -sS -X POST localhost:8000/stop_profile >> \$RUN/sweep.log
CMDS
fi
# TAG already holds this value in this shell, so "$TAG" below expands the same
# with or without the prefix. The prefix only exports TAG to session.sh.
# shellcheck disable=SC2097,SC2098
SERVE_ARGS="--max-num-seqs 256 $SERVE_EXTRA" TAG=$TAG SPEC="$SPEC" \
  dfx/session.sh "$TAG" "$ENV_EXTRA" "$HY4_KIT/dfx/runs/sonnet_points_$TAG.sh"
