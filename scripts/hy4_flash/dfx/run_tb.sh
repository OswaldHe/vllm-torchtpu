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

# TB0 (token bias off) then TB1 (on), same source snapshot, K13, M13i flags.
. "$(dirname "${BASH_SOURCE[0]}")/../kit_env.sh"
cd $HY4_KIT
E="TPU_HY4_DFLY_SKIP_DRAFTS=1 TPU_HY4_DFLY_MEMORY=1 TPU_HY4_DFLY_DRAFTER_DRAFTS=7 TPU_HY4_DFLY_SKIP_BELOW=0"
export SRC=$HY4_KIT/dfx/snap/src_tb
export SPEC='{"method": "dfly", "num_speculative_tokens": 13}'
TAG=TB0 bash dfx/session.sh TB0 "$E" dfx/tb_cmds.sh
TAG=TB1 bash dfx/session.sh TB1 "$E TPU_HY4_DFLY_TOKEN_BIAS=1" dfx/tb_cmds.sh
