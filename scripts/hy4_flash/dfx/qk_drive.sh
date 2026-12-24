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

# The starting point on the same prompts: the checkpoint's DFly (five drafts, no skip, checkpoint correction); src_bkt.
. "$(dirname "${BASH_SOURCE[0]}")/../kit_env.sh"
export SRC=$HY4_KIT/dfx/snap/src_bkt
K5='{"method": "dfly", "num_speculative_tokens": 5}'
SWEEP=SWK5 TAG=QBK5 SPEC="$K5" dfx/session.sh QBK5 "" dfx/qb_cmds.sh
