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

# The batch-size schedule with the SparseCore token memory and the retrained correction (TB), src_corr.
. "$(dirname "${BASH_SOURCE[0]}")/../kit_env.sh"
S=$HY4_KIT/dfx/snap
export SRC=$S/src_corr
ENVS="TPU_HY4_DFLY_SKIP_DRAFTS=1 TPU_HY4_DFLY_MEMORY=1 TPU_HY4_DFLY_DRAFTER_DRAFTS=7 TPU_HY4_DFLY_SKIP_BELOW=0 TPU_HY4_DFLY_WEIGHTS=$HY4_KIT/dfx/corr/serve7.safetensors"
BS='{"method": "dfly", "num_speculative_tokens": 13, "num_speculative_tokens_per_batch_size": [[1, 1, 13], [2, 64, 7]]}'
for set in he:C fresh:CF sb:CSB; do
  cmds=dfx/${set%%:*}_cmds.sh; p=${set##*:}
  TAG=${p}TB SPEC="$BS" dfx/session.sh ${p}TB "$ENVS" $cmds
done
