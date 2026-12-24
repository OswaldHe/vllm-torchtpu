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

# Old vs early-exit verify select at the served shapes, then block rows at R=1.
. "$(dirname "${BASH_SOURCE[0]}")/../../kit_env.sh"
cd $HY4_KIT/sc2/micro
source $VLLM_VENV/bin/activate
for spec in "8192 1 64" "16384 1 64" "32768 1 64" "32768 1 16" "32768 1 8" "16384 1 16" "8192 1 16" "32768 2 16" "32768 8 64" "16384 8 64" "8192 8 64" "32768 32 64"; do
  set -- $spec
  python sel_exit.py $1 $2 $3 2>&1 | grep -E "select_verify|identical|Error|error" | head -5
done
# Where the time goes (early-exit kernel copy, parts skipped).
for spec in "32768 1 64" "32768 1 16" "8192 1 64" "32768 8 64"; do
  for k in none radix pack both; do
    DBG_SKIP=$k python sel_dbg.py $spec 2>&1 | grep -E "select_verify|Error|error" | head -3
  done
done
for spec in "32768 1 64" "32768 8 64"; do
  for k in none pack; do
    DBG_MOD=indexpool_dbg2 DBG_SKIP=$k python sel_dbg.py $spec 2>&1 | grep -E "select_verify|Error|error" | head -3
  done
done
