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

# Same-source re-baseline (dfx-dev e96a19e3): D0, HS7 (K7 + adaptive skip) and BS (K13 + memory at one
# request, K7 from two) on the held-out, fresh and Spec-Bench sets, interleaved per set.
S=$HY4_KIT/dfx/snap
export SRC=$S/src_e96
SKIP="TPU_HY4_DFLY_SKIP_DRAFTS=1 TPU_HY4_DFLY_SKIP_BELOW=0"
MEM="TPU_HY4_DFLY_SKIP_DRAFTS=1 TPU_HY4_DFLY_MEMORY=1 TPU_HY4_DFLY_DRAFTER_DRAFTS=7 TPU_HY4_DFLY_SKIP_BELOW=0"
K5='{"method": "dfly", "num_speculative_tokens": 5}'
K7='{"method": "dfly", "num_speculative_tokens": 7}'
BS='{"method": "dfly", "num_speculative_tokens": 13, "num_speculative_tokens_per_batch_size": [[1, 1, 13], [2, 64, 7]]}'
for set in he:R fresh:RF sb:RSB; do
  cmds=dfx/${set%%:*}_cmds.sh; p=${set##*:}
  TAG=${p}D0 SPEC="$K5" dfx/session.sh ${p}D0 "" $cmds
  TAG=${p}S7 SPEC="$K7" dfx/session.sh ${p}S7 "$SKIP" $cmds
  TAG=${p}BS SPEC="$BS" dfx/session.sh ${p}BS "$MEM" $cmds
done
