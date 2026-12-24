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

# K13 + adaptive skip with its retrained correction (serve13 = k13_lr15), same snapshot as the
# trained-K7 sessions (CT7, CFT7, CSBT7): held-out, fresh, Spec-Bench.
. "$(dirname "${BASH_SOURCE[0]}")/../kit_env.sh"
while pgrep -f after13.sh > /dev/null; do sleep 30; done
S=$HY4_KIT/dfx/snap
export SRC=$S/src_corr
W13="TPU_HY4_DFLY_SKIP_DRAFTS=1 TPU_HY4_DFLY_SKIP_BELOW=0 TPU_HY4_DFLY_WEIGHTS=$HY4_KIT/dfx/corr/serve13.safetensors"
K13='{"method": "dfly", "num_speculative_tokens": 13}'
for set in he:C fresh:CF sb:CSB; do
  cmds=dfx/${set%%:*}_cmds.sh; p=${set##*:}
  TAG=${p}T13 SPEC="$K13" dfx/session.sh ${p}T13 "$W13" $cmds
done
