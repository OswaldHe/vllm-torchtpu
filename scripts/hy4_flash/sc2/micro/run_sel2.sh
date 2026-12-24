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

# The shipped select (worktree) vs the current one: verify windows at the
# served block sizes and 1,024-token prefill chunks.
. "$(dirname "${BASH_SOURCE[0]}")/../../kit_env.sh"
cd $HY4_KIT/sc2/micro
source $VLLM_VENV/bin/activate
for spec in "8192 1 64" "16384 1 64" "32768 1 64" "32768 1 16" "8192 8 64" "16384 8 64" "32768 8 64" "32768 32 64" "8192 1 0 0 1024" "16384 1 0 0 1024" "32768 1 0 0 1024"; do
  python sel_exit.py $spec 2>&1 | grep -E "select_|identical|Error" | head -4
done
