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

# Usage: full_table.sh TAG — the eight README configurations against the running server.
. "$(dirname "${BASH_SOURCE[0]}")/kit_env.sh"
cd "$(dirname "$(realpath "$0")")"
T=$1
for c in "1024 1 6" "1024 8 32" "1024 32 128" "1024 64 256" "8192 1 4" "8192 8 32" "8192 16 64" "8192 32 96"; do
  set -- $c
  ./bench_hy4.sh $1 1024 $2 $3 _$T > /dev/null
done
$VLLM_VENV/bin/python table_md.py $T
