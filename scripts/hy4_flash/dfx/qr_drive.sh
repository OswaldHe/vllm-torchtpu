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

# QR: T7 + tree (src_gate), the held-out confirmation against Q7 (pre-registered 18:30); then the tree-off profile.
. "$(dirname "${BASH_SOURCE[0]}")/../kit_env.sh"
T7="TPU_HY4_DFLY_SKIP_DRAFTS=1 TPU_HY4_DFLY_SKIP_BELOW=0 TPU_HY4_DFLY_WEIGHTS=$HY4_KIT/dfx/corr/serve7.safetensors"
K7='{"method": "dfly", "num_speculative_tokens": 7}'
SRC=$HY4_KIT/dfx/snap/src_gate TAG=QR SPEC="$K7" dfx/session.sh QR "$T7 TPU_HY4_DFLY_TREE=1" dfx/qr_cmds.sh
export PROFADD='{"phased_profiler_decode_only_kv_len_threshold": 16, "phased_profiler_prefill_only_kv_len_threshold": 24576}'
SRC=$HY4_KIT/dfx/snap/src_one TAG=PR7 SPEC="$K7" dfx/session.sh PR7 "$T7" dfx/tprof2_cmds.sh
