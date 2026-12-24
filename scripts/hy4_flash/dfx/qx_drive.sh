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

# Context-limit confirmation (pre-registered): tree off and tree + TPU_HY4_DFLY_TREE_MAX_CONTEXT=4096, src_ctx.
. "$(dirname "${BASH_SOURCE[0]}")/../kit_env.sh"
export SRC=$HY4_KIT/dfx/snap/src_ctx
T7="TPU_HY4_DFLY_SKIP_DRAFTS=1 TPU_HY4_DFLY_SKIP_BELOW=0 TPU_HY4_DFLY_WEIGHTS=$HY4_KIT/dfx/corr/serve7.safetensors"
K7='{"method": "dfly", "num_speculative_tokens": 7}'
TAG=QXL SPEC="$K7" dfx/session.sh QXL "$T7 TPU_HY4_DFLY_TREE=1 TPU_HY4_DFLY_TREE_MAX_CONTEXT=4096" dfx/qx_cmds.sh
TAG=QX0 SPEC="$K7" dfx/session.sh QX0 "$T7" dfx/qx_cmds.sh
