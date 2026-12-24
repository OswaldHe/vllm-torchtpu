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
. "$(dirname "${BASH_SOURCE[0]}")/kit_env.sh"
LOG=$(realpath -m "$1"); shift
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
exec vllm serve tencent/Hy4-flash-FP8 \
  --served-model-name tencent/Hy4-flash-FP8 \
  --tensor-parallel-size 8 --enable-expert-parallel --enable-ep-weight-filter \
  --kv-cache-dtype fp8 --no-enable-prefix-caching \
  --port 8000 "$@" > "$LOG" 2>&1
