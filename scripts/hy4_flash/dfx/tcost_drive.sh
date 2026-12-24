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

# Dev comparison of the second path's cost gate (src_cost): tree off, tree without costs, model costs, 2x costs.
. "$(dirname "${BASH_SOURCE[0]}")/../kit_env.sh"
export SRC=$HY4_KIT/dfx/snap/src_cost
T7="TPU_HY4_DFLY_SKIP_DRAFTS=1 TPU_HY4_DFLY_SKIP_BELOW=0 TPU_HY4_DFLY_WEIGHTS=$HY4_KIT/dfx/corr/serve7.safetensors"
K7='{"method": "dfly", "num_speculative_tokens": 7}'
TAG=DCOF SPEC="$K7" dfx/session.sh DCOF "$T7" dfx/tcost_cmds.sh
TAG=DCT0 SPEC="$K7" dfx/session.sh DCT0 "$T7 TPU_HY4_DFLY_TREE=1" dfx/tcost_cmds.sh
TAG=DCTG SPEC="$K7" dfx/session.sh DCTG "$T7 TPU_HY4_DFLY_TREE=1 TPU_HY4_DFLY_TREE_COST=0.053 TPU_HY4_DFLY_TREE_COST_PER_1K=0.0024 TPU_HY4_DFLY_TREE_NODE_COST=0.013" dfx/tcost_cmds.sh
TAG=DCT2 SPEC="$K7" dfx/session.sh DCT2 "$T7 TPU_HY4_DFLY_TREE=1 TPU_HY4_DFLY_TREE_COST=0.106 TPU_HY4_DFLY_TREE_COST_PER_1K=0.0048 TPU_HY4_DFLY_TREE_NODE_COST=0.026" dfx/tcost_cmds.sh
