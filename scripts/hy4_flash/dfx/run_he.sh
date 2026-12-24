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

# HE: the pushed build (main tree, 1412a6b0) with the M13i flags, K13; HD2: the D0 path (K5, no flags).
. "$(dirname "${BASH_SOURCE[0]}")/../kit_env.sh"
cd $HY4_KIT
E="TPU_HY4_DFLY_SKIP_DRAFTS=1 TPU_HY4_DFLY_MEMORY=1 TPU_HY4_DFLY_DRAFTER_DRAFTS=7 TPU_HY4_DFLY_SKIP_BELOW=0"
TAG=HE SPEC='{"method": "dfly", "num_speculative_tokens": 13}' bash dfx/session.sh HE "$E" dfx/he_cmds.sh
TAG=HD2 bash dfx/session.sh HD2 "" dfx/he_cmds.sh
