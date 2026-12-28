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

# Usage: serve_hy4.sh <log> [extra vllm args...]
#
# HY4_MODE picks the server settings that gave the best measured result for a
# workload. Unset, the server takes only the arguments and the environment it
# is given.
#   HY4_MODE=chat   standard chat: the final configuration of the report's
#                   concurrency sweep (the Pareto frontier) and of its chat
#                   revenue. No prefix caching, 1,024-token steps, up to 256
#                   requests, a 34,816-token context, the draft tree at
#                   concurrency 1.
#   HY4_MODE=agent  multi-turn agent sessions: prefix caching, a 131,072-token
#                   context, 2,048-token steps, 0.96 of the HBM, up to 64
#                   requests, and a KV store in host memory
#                   (HY4_HOST_STORE_BYTES, default 400 GB) that also keeps each
#                   reply's KV.
# K sets the draft tokens per step (default 7; 5 earns the most on chat
# prompts at concurrency 128 and above). A mode's environment settings are
# defaults: a variable that is already set keeps its value. Its vllm flags
# come after the given ones, so they win.
# HY4_PRINT_CMD=1 prints the mode's environment and the vllm command, and
# starts nothing.
. "$(dirname "${BASH_SOURCE[0]}")/kit_env.sh"
LOG=$(realpath -m "$1"); shift
MODE_ENV=()
MODE_ARGS=()
mode_env() {  # NAME=VALUE ...: defaults of this mode
  local kv name
  for kv in "$@"; do
    name=${kv%%=*}
    [ -n "${!name:-}" ] || export "$kv"
    export "$name"
    MODE_ENV+=("$name=${!name}")
  done
}
if [ -n "${HY4_MODE:-}" ]; then
  # Both modes: 7 drafts with adaptive skipping and the retrained correction,
  # greedy tokens from vocabulary shards, sequence-parallel iHC streams.
  mode_env TPU_HY4_DFLY_SKIP_DRAFTS=1 TPU_HY4_DFLY_SKIP_BELOW=0 \
    TPU_HY4_DFLY_WEIGHTS=$HY4_KIT/dfx/corr/serve7.safetensors \
    TPU_GREEDY_TOP_TOKENS=1 TPU_HY4_SEQUENCE_PARALLEL=1
  MODE_ARGS=(--speculative-config "{\"method\": \"dfly\", \"num_speculative_tokens\": ${K:-7}}")
  case "$HY4_MODE" in
    chat)
      mode_env TPU_HY4_DFLY_TREE=1 TPU_HY4_DFLY_TREE_MAX_CONTEXT=4096
      MODE_ARGS+=(--max-model-len 34816 --max-num-batched-tokens 1024 --max-num-seqs 256
        --no-enable-prefix-caching)
      ;;
    agent)
      mode_env TPU_HY4_WINDOW_KV=1 TPU_HY4_DSA_KV_SHARDS=8 TPU_HY4_INDEXPOOL_SC_SINGLE_BUFFER=1 \
        TPU_HY4_INDEXPOOL_VERIFY_PAGES=4 TPU_HY4_INDEXPOOL_SPLIT_VERIFY=16384 TPU_HY4_INDEXPOOL_FP8=1 \
        TPU_HY4_DFLY_SHARD_COMPACT=16 TPU_HY4_DFLY_SHARD_COMPACT_WINDOWS=16384
      KVT='{"kv_connector":"TPURaidenOffloadingConnector","kv_connector_module_path":"vllm_torchtpu.offload.raiden_connector","kv_role":"kv_both","kv_connector_extra_config":{"cpu_bytes_to_use":'"${HY4_HOST_STORE_BYTES:-400000000000}"',"raiden_controller_port":27801,"raiden_job_name":"hy4-offload","offload_prompt_only":false}}'
      MODE_ARGS+=(--max-model-len 131072 --max-num-batched-tokens 2048 --max-num-seqs 64
        --gpu-memory-utilization 0.96 --enable-prefix-caching --enable-prompt-tokens-details
        --kv-transfer-config "$KVT")
      ;;
    *) echo "HY4_MODE must be chat or agent, not '$HY4_MODE'" >&2; exit 2 ;;
  esac
fi
cd $VLLM_REPO
source $VLLM_VENV/bin/activate
export PATH=$HOME/.local/bin:$PATH
export PYTHONWARNINGS="ignore:<TorchTpu/Performance/TcMalloc/"
export TPU_SPARSE_MLA_NOPE_LAYOUT=${TPU_SPARSE_MLA_NOPE_LAYOUT:-tensorcore}
export TPU_SPARSE_MLA_ROPE_LAYOUT=${TPU_SPARSE_MLA_ROPE_LAYOUT:-tensorcore}
export USE_MOE_SPARSE_CORE=${USE_MOE_SPARSE_CORE:-0}
export TPU_MOE_SKIP_PADDED_TOKENS=${TPU_MOE_SKIP_PADDED_TOKENS:-1}
export ONEHOT_MOE_PERMUTE_THRESHOLD=${ONEHOT_MOE_PERMUTE_THRESHOLD:-1024}
# Lets XLA overlap the SparseCore Engram reads of prefill chunks (runs/kSC6/REPORT.md).
export LIBTPU_INIT_ARGS=${LIBTPU_INIT_ARGS:---xla_tpu_rerun_latency_hiding_scheduler_post_sc_assignment=true}
CMD=(vllm serve tencent/Hy4-flash-FP8
  --served-model-name tencent/Hy4-flash-FP8
  --tensor-parallel-size 8 --enable-expert-parallel --enable-ep-weight-filter
  --kv-cache-dtype fp8 --no-enable-prefix-caching
  --port 8000 "$@" "${MODE_ARGS[@]}")
if [ -n "${HY4_PRINT_CMD:-}" ]; then
  printf '%s\n' "${MODE_ENV[@]}"
  printf '%q ' "${CMD[@]}"; echo
  exit 0
fi
exec "${CMD[@]}" > "$LOG" 2>&1
