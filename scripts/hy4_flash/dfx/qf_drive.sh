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

# Pre-registered fresh2 confirmation (21:15): tree off, tree, tree + model costs; src_cost (= 7c4bca4f).
. "$(dirname "${BASH_SOURCE[0]}")/../kit_env.sh"
export SRC=$HY4_KIT/dfx/snap/src_cost
T7="TPU_HY4_DFLY_SKIP_DRAFTS=1 TPU_HY4_DFLY_SKIP_BELOW=0 TPU_HY4_DFLY_WEIGHTS=$HY4_KIT/dfx/corr/serve7.safetensors"
K7='{"method": "dfly", "num_speculative_tokens": 7}'
TAG=QF0 SPEC="$K7" dfx/session.sh QF0 "$T7" dfx/qf_cmds.sh
TAG=QFT SPEC="$K7" dfx/session.sh QFT "$T7 TPU_HY4_DFLY_TREE=1" dfx/qf_cmds.sh
TAG=QFG SPEC="$K7" dfx/session.sh QFG "$T7 TPU_HY4_DFLY_TREE=1 TPU_HY4_DFLY_TREE_COST=0.053 TPU_HY4_DFLY_TREE_COST_PER_1K=0.0024 TPU_HY4_DFLY_TREE_NODE_COST=0.013" dfx/qf_cmds.sh
