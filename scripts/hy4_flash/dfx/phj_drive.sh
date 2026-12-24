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

# c1 JSON profiles of K7 + adaptive skip (PJ7) and the batch-size schedule with the memory (PJBS), src_e96.
S=$HY4_KIT/dfx/snap
export SRC=$S/src_e96
export PROFADD='{"phased_profiler_decode_only_kv_len_threshold": 300, "phased_profiler_prefill_only_kv_len_threshold": 24576}'
SKIP="TPU_HY4_DFLY_SKIP_DRAFTS=1 TPU_HY4_DFLY_SKIP_BELOW=0"
MEM="TPU_HY4_DFLY_SKIP_DRAFTS=1 TPU_HY4_DFLY_MEMORY=1 TPU_HY4_DFLY_DRAFTER_DRAFTS=7 TPU_HY4_DFLY_SKIP_BELOW=0"
SPEC='{"method": "dfly", "num_speculative_tokens": 7}' TAG=PJ7 bash dfx/session.sh PJ7 "$SKIP" dfx/phj_cmds.sh
SPEC='{"method": "dfly", "num_speculative_tokens": 13, "num_speculative_tokens_per_batch_size": [[1, 1, 13], [2, 64, 7]]}' TAG=PJBS bash dfx/session.sh PJBS "$MEM" dfx/phj_cmds.sh
