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

# Output tok/s against concurrency up to 256 on sonnet 1k / 1k: T7 (seven drafts, adaptive skipping, the
# retrained correction) and no speculation, both with room for 256 sequences.
. "$(dirname "${BASH_SOURCE[0]}")/../kit_env.sh"
T7="TPU_HY4_DFLY_SKIP_DRAFTS=1 TPU_HY4_DFLY_SKIP_BELOW=0 TPU_HY4_DFLY_WEIGHTS=$HY4_KIT/dfx/corr/serve7.safetensors"
K7='{"method": "dfly", "num_speculative_tokens": 7}'
# T7 keeps 1,024-token steps (up to 128 requests verified a step). With 2,048-token steps its rejection
# sampler's precompile ran out of HBM: a 944 MB buffer at the default HBM share (854 MB free), and a
# 1.85 GB program reservation at --gpu-memory-utilization 0.88 (1.62 GB free).
SERVE_ARGS="--max-num-seqs 256" TAG=CT7 SPEC="$K7" dfx/session.sh CT7 "$T7" dfx/conc_cmds.sh
SERVE_ARGS="--max-num-seqs 256 --max-num-batched-tokens 2048" TAG=CNS SPEC=none dfx/session.sh CNS "" dfx/conc_cmds.sh
