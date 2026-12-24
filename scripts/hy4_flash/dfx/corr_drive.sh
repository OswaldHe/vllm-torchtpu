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

# The retrained hidden correction (TPU_HY4_DFLY_WEIGHTS, dfx/corr/serve7.safetensors = k7b_base_lr15)
# against the base one, both K7 + adaptive skip from one snapshot (src_corr = 83cd9e2b + the weights
# override), on the held-out, fresh and Spec-Bench sets, interleaved per set.
. "$(dirname "${BASH_SOURCE[0]}")/../kit_env.sh"
S=$HY4_KIT/dfx/snap
export SRC=$S/src_corr
SKIP="TPU_HY4_DFLY_SKIP_DRAFTS=1 TPU_HY4_DFLY_SKIP_BELOW=0"
W7="$SKIP TPU_HY4_DFLY_WEIGHTS=$HY4_KIT/dfx/corr/serve7.safetensors"
K7='{"method": "dfly", "num_speculative_tokens": 7}'
for set in he:C fresh:CF sb:CSB; do
  cmds=dfx/${set%%:*}_cmds.sh; p=${set##*:}
  TAG=${p}T7 SPEC="$K7" dfx/session.sh ${p}T7 "$W7" $cmds
  TAG=${p}S7 SPEC="$K7" dfx/session.sh ${p}S7 "$SKIP" $cmds
done
