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

# The final configuration on the standard tasks: seven draft tokens, draft
# skipping, the retrained correction and the second path with its
# 4,096-token limit, then dfx/qb_cmds.sh (task prompts at concurrency 1, 2
# and 8, the smoke test, ARC-Challenge and the concurrency-1 speed sweep).
# shellcheck source=/dev/null
. "$(dirname "${BASH_SOURCE[0]}")/../kit_env.sh"
K7='{"method": "dfly", "num_speculative_tokens": 7}'
export HY4_MODE=chat
SWEEP=SWL TAG=${1:-QBF} SPEC="$K7" dfx/session.sh "${1:-QBF}" "" dfx/qb_cmds.sh
