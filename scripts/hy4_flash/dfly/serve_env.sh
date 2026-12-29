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

# serve_hy4.sh with the kCO expert placement of runs/kCO/
# (TPU_EXPERT_PLACEMENT=FILE picks another), tcmalloc, the phased profiler and
# its profile dir. Usage: serve_env.sh RUN_DIR [extra args]
# shellcheck source=/dev/null
. "$(dirname "${BASH_SOURCE[0]}")/../kit_env.sh"
RUN=$(realpath -m "$1"); shift
mkdir -p "$RUN/prof"
cd "$HY4_KIT" || exit 1
export TPU_EXPERT_PLACEMENT=${TPU_EXPERT_PLACEMENT:-$HY4_KIT/runs/kCO/placement.json}
export USE_PHASED_PROFILER=true
export HY4_ADDITIONAL_CONFIG=${HY4_ADDITIONAL_CONFIG:-'{"phased_profiler_decode_only_kv_len_threshold": 1100}'}
export LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libtcmalloc_minimal.so.4
export TCMALLOC_LARGE_ALLOC_REPORT_THRESHOLD=1099511627776
exec ./serve_hy4.sh "$RUN/serve.log" --max-model-len 10240 \
  --max-num-batched-tokens 1024 --max-num-seqs 64 \
  --profiler-config.profiler torch --profiler-config.torch_profiler_dir "$RUN/prof" \
  --profiler-config.max_iterations 8 --profiler-config.ignore_frontend true "$@"
