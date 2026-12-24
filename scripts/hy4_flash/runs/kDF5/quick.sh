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

# A subset of benches.sh: Spec-Bench c1/c64, random 1k c1/c64, 8k c1/c32. Usage: quick.sh TAG
. "$(dirname "${BASH_SOURCE[0]}")/../../kit_env.sh"
TAG=$1
cd $HY4_KIT
for spec in "1 80" "64 480"; do
  set -- $spec
  B=$(dfly/accept.sh)
  echo "== specbench c$1"; dfly/bench_specbench.sh $1 $2 $TAG > /dev/null
  grep -E 'Output token throughput|Median TPOT|Median TTFT' logs/specbench_c$1_$TAG.log | awk '{print $NF}' | tr '\n' ' '; echo
  A=$(dfly/accept.sh); [ -n "$A" ] && python3 -I dfly/accept_diff.py "$B" "$A" 2>/dev/null
done
for spec in "1024 1 6 c1a" "1024 64 256 c64a" "8192 1 4 c1a" "8192 32 96 c32a"; do
  set -- $spec
  B=$(dfly/accept.sh)
  echo "== isl $1 c$2"; ./bench_hy4.sh $1 1024 $2 $3 $TAG$4 > /dev/null
  grep -E 'Output token throughput|Median TPOT|Median TTFT' logs/bench_hy4_isl$1_osl1024_c$2$TAG$4.log | awk '{print $NF}' | tr '\n' ' '; echo
  A=$(dfly/accept.sh); [ -n "$A" ] && python3 -I dfly/accept_diff.py "$B" "$A" 2>/dev/null
done
echo BENCH_DONE
