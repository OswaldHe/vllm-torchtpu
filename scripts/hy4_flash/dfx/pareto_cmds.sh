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

# bench_sweep.sh's sonnet rows at concurrency 1 to 128, 4 requests per slot (at least 16).
. "$(dirname "${BASH_SOURCE[0]}")/../kit_env.sh"
cd $HY4_KIT
C="${CONCS:-1 2 4 8 16 32 64 96 128}"
L1="$C" L8="$C" L16="$C" L32="$C" bash bench_sweep.sh $TAG > $RUN/sweep.log 2>&1
