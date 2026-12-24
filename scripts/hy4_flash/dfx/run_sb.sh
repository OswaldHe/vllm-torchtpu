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

# After the fresh confirmation: Spec-Bench for D0, HS7's config and HE's config. Main tree.
. "$(dirname "${BASH_SOURCE[0]}")/../kit_env.sh"
cd $HY4_KIT
until grep -q FD0_DONE dfx/runs/fresh.log; do sleep 30; done
TAG=SBD0 bash dfx/session.sh SBD0 "" dfx/sb_cmds.sh
TAG=SBS7 SPEC='{"method": "dfly", "num_speculative_tokens": 7}' bash dfx/session.sh SBS7 "TPU_HY4_DFLY_SKIP_DRAFTS=1 TPU_HY4_DFLY_SKIP_BELOW=0" dfx/sb_cmds.sh
TAG=SBE SPEC='{"method": "dfly", "num_speculative_tokens": 13}' bash dfx/session.sh SBE "TPU_HY4_DFLY_SKIP_DRAFTS=1 TPU_HY4_DFLY_MEMORY=1 TPU_HY4_DFLY_DRAFTER_DRAFTS=7 TPU_HY4_DFLY_SKIP_BELOW=0" dfx/sb_cmds.sh
