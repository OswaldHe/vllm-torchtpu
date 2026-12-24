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

# Confirmation on fresh sets: FS7 (K7, skip, adaptive; the pick) and FD0 (D0: K5, no flags). Main tree.
. "$(dirname "${BASH_SOURCE[0]}")/../kit_env.sh"
cd $HY4_KIT
TAG=FS7 SPEC='{"method": "dfly", "num_speculative_tokens": 7}' bash dfx/session.sh FS7 "TPU_HY4_DFLY_SKIP_DRAFTS=1 TPU_HY4_DFLY_SKIP_BELOW=0" dfx/fresh_cmds.sh
TAG=FD0 bash dfx/session.sh FD0 "" dfx/fresh_cmds.sh
