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

# Ceiling for an acceptance-driven window: K3 + adaptive skip (base correction) on the held-out sets,
# same snapshot as CS7 (src_corr).
S=$HY4_KIT/dfx/snap
export SRC=$S/src_corr
TAG=CS3 SPEC='{"method": "dfly", "num_speculative_tokens": 7, "num_speculative_tokens_per_batch_size": [[1, 64, 3]]}' dfx/session.sh CS3 "TPU_HY4_DFLY_SKIP_DRAFTS=1 TPU_HY4_DFLY_SKIP_BELOW=0" dfx/he_cmds.sh
