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

# Waits for the JSON profiles, then dumps the K7 + skip drafter's slot states (src_tdump).
. "$(dirname "${BASH_SOURCE[0]}")/../kit_env.sh"
while pgrep -f phj_drive.sh > /dev/null; do sleep 20; done
S=$HY4_KIT/dfx/snap
export SRC=$S/src_tdump
mkdir -p dfx/runs/TD7
SKIP="TPU_HY4_DFLY_SKIP_DRAFTS=1 TPU_HY4_DFLY_SKIP_BELOW=0 HY4_TDUMP=$HY4_KIT/dfx/runs/TD7/dump"
SPEC='{"method": "dfly", "num_speculative_tokens": 7}' TAG=TD7 bash dfx/session.sh TD7 "$SKIP" dfx/tdump_cmds.sh
