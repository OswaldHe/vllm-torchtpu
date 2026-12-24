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

# Pareto probe of one build: the server setup of every probe (131,072-token context, prefix
# caching on, 128 sequences, the final DFly configuration without the second path) with extra
# environment, then dfx/probe_cmds.sh. Usage: probe_drive.sh TAG ["ENV=..."]  (SRC=DIR serves
# another source tree; SERVE_EXTRA adds vllm serve flags.)
. "$(dirname "${BASH_SOURCE[0]}")/../kit_env.sh"
TAG=$1; EXTRA=${2:-}
FINAL="TPU_HY4_DFLY_SKIP_DRAFTS=1 TPU_HY4_DFLY_SKIP_BELOW=0 TPU_HY4_DFLY_WEIGHTS=$HY4_KIT/dfx/corr/serve7.safetensors VLLM_SERVER_DEV_MODE=1"
K7='{"method": "dfly", "num_speculative_tokens": 7}'
SERVE_ARGS="--max-model-len 131072 --max-num-seqs 128 --enable-prompt-tokens-details --enable-prefix-caching $SERVE_EXTRA" \
  TAG=$TAG SPEC="$K7" dfx/session.sh "PR_$TAG" "$FINAL $EXTRA" dfx/probe_cmds.sh
