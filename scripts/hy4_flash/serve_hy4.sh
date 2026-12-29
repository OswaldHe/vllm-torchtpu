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
# The model's own settings go in the "hy4_flash" section of
# --additional-config (models/hy_v4_flash/settings.py). A mode sets its
# profile and the retrained correction there. HY4_SETTINGS is a JSON object
# merged over that section, for example '{"debug": {"dfly_tree": false}}', or
# a whole section when HY4_MODE is unset. HY4_ADDITIONAL_CONFIG is a JSON
# object of other --additional-config keys. The script passes one
# --additional-config flag with both.
# HY4_PRINT_CMD=1 prints the mode's environment and the vllm command, and
# starts nothing.
# shellcheck source=/dev/null
. "$(dirname "${BASH_SOURCE[0]}")/kit_env.sh"
LOG=$(realpath -m "$1"); shift
MODE_ENV=()
MODE_ARGS=()
mode_env() {  # NAME=VALUE ...: defaults of this mode
  local kv name
  for kv in "$@"; do
    name=${kv%%=*}
    [ -n "${!name:-}" ] || export "${kv?}"
    export "${name?}"
    MODE_ENV+=("$name=${!name}")
  done
}
if [ -n "${HY4_MODE:-}" ]; then
  # Both modes: 7 drafts, greedy tokens from vocabulary shards, and the
  # profile's settings with the retrained correction.
  mode_env TPU_GREEDY_TOP_TOKENS=1
  MODE_ARGS=(--speculative-config "{\"method\": \"dfly\", \"num_speculative_tokens\": ${K:-7}}")
  case "$HY4_MODE" in
    chat)
      MODE_ARGS+=(--max-model-len 34816 --max-num-batched-tokens 1024 --max-num-seqs 256
        --no-enable-prefix-caching)
      ;;
    agent)
      KVT='{"kv_connector":"TPURaidenOffloadingConnector","kv_connector_module_path":"vllm_torchtpu.offload.raiden_connector","kv_role":"kv_both","kv_connector_extra_config":{"cpu_bytes_to_use":'"${HY4_HOST_STORE_BYTES:-400000000000}"',"raiden_controller_port":27801,"raiden_job_name":"hy4-offload","offload_prompt_only":false}}'
      MODE_ARGS+=(--max-model-len 131072 --max-num-batched-tokens 2048 --max-num-seqs 64
        --gpu-memory-utilization 0.96 --enable-prefix-caching --enable-prompt-tokens-details
        --kv-transfer-config "$KVT")
      ;;
    *) echo "HY4_MODE must be chat or agent, not '$HY4_MODE'" >&2; exit 2 ;;
  esac
fi
# One --additional-config: the other keys, and the hy4_flash section (the
# mode's profile and correction file, then HY4_SETTINGS over them).
SETTINGS=${HY4_SETTINGS:-}
ADDITIONAL=${HY4_ADDITIONAL_CONFIG:-}
if [ -n "${HY4_MODE:-}$SETTINGS$ADDITIONAL" ]; then
  ADD=$(python3 -I -c '
import json, sys
mode, weights, section, other = sys.argv[1:5]
config = json.loads(other) if other else {}
hy4 = {"profile": mode, "dfly_weights": weights} if mode else {}
hy4.update(json.loads(section) if section else {})
if hy4:
    config["hy4_flash"] = hy4
print(json.dumps(config))
' "${HY4_MODE:-}" "$HY4_KIT/dfx/corr/serve7.safetensors" "$SETTINGS" "$ADDITIONAL") || exit 2
  MODE_ARGS+=(--additional-config "$ADD")
fi
cd "$VLLM_REPO" || exit 1
# shellcheck source=/dev/null
source "$VLLM_VENV/bin/activate"
export PATH=$HOME/.local/bin:$PATH
export PYTHONWARNINGS="ignore:<TorchTpu/Performance/TcMalloc/"
export TPU_SPARSE_MLA_NOPE_LAYOUT=${TPU_SPARSE_MLA_NOPE_LAYOUT:-tensorcore}
export TPU_SPARSE_MLA_ROPE_LAYOUT=${TPU_SPARSE_MLA_ROPE_LAYOUT:-tensorcore}
export USE_MOE_SPARSE_CORE=${USE_MOE_SPARSE_CORE:-0}
export TPU_MOE_SKIP_PADDED_TOKENS=${TPU_MOE_SKIP_PADDED_TOKENS:-1}
export ONEHOT_MOE_PERMUTE_THRESHOLD=${ONEHOT_MOE_PERMUTE_THRESHOLD:-1024}
# Lets XLA overlap the SparseCore Engram reads of prefill chunks.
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
