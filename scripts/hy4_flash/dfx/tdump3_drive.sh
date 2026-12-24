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

# Dumps the K7 + skip drafter's slot states on the third training set (src_dump = 0caeba1b).
. "$(dirname "${BASH_SOURCE[0]}")/../kit_env.sh"
S=$HY4_KIT/dfx/snap
export SRC=$S/src_dump
mkdir -p dfx/runs/TD7c
ENVS="TPU_HY4_DFLY_SKIP_DRAFTS=1 TPU_HY4_DFLY_SKIP_BELOW=0 TPU_HY4_DFLY_DUMP=$HY4_KIT/dfx/runs/TD7c/dump"
SPEC='{"method": "dfly", "num_speculative_tokens": 7}' TAG=TD7c bash dfx/session.sh TD7c "$ENVS" dfx/tdump3_cmds.sh
