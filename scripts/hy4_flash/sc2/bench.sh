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

# Random-row matrix (ISL x 1024 output), with DFly acceptance per row. Usage:
#   bench.sh TAG [spec ...]   spec = "ISL CONC PROMPTS"
. "$(dirname "${BASH_SOURCE[0]}")/../kit_env.sh"
TAG=$1; shift
cd $HY4_KIT
SPECS=("$@")
[ ${#SPECS[@]} -eq 0 ] && SPECS=("1024 1 6" "1024 8 32" "1024 32 128" "8192 1 4" "8192 8 32" "16384 1 3" "16384 8 16" "32768 1 3" "32768 8 16")
for spec in "${SPECS[@]}"; do
  set -- $spec
  B=$(dfly/accept.sh)
  echo "== isl $1 c$2"; ./bench_hy4.sh $1 1024 $2 $3 $TAG > /dev/null
  grep -E 'Output token throughput|Median TPOT|Median TTFT' logs/bench_hy4_isl$1_osl1024_c$2$TAG.log | awk '{print $NF}' | tr '\n' ' '; echo
  A=$(dfly/accept.sh); [ -n "$A" ] && python3 -I dfly/accept_diff.py "$B" "$A" 2>/dev/null
done
echo BENCH_DONE
