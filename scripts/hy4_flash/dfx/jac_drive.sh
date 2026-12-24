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

# TPU_HY4_DFLY_HEAD_PASSES sweep on the in-sample prompts, K7 + adaptive skip (src_jac2 snapshot:
# the batched passes read the program's own token rows).
S=$HY4_KIT/dfx/snap
export SRC=$S/src_jac2
export SPEC='{"method": "dfly", "num_speculative_tokens": 7}'
for p in 2 0 1 3; do
  TAG=JB$p bash dfx/session.sh JB$p "TPU_HY4_DFLY_SKIP_DRAFTS=1 TPU_HY4_DFLY_SKIP_BELOW=0 TPU_HY4_DFLY_HEAD_PASSES=$p" dfx/jac_cmds.sh
done
