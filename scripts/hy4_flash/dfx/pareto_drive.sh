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

# Sonnet 1k, 8k, 16k and 32k input with 1,024 output tokens at concurrency 1 to 128, plus
# Spec-Bench (c1, c32) and thinking-on math (c1, c8): bench_sweep.sh's rows with the final DFly
# configuration (changes 1 to 4, 7 and 8 of the model README, greedy tokens from the vocabulary
# shards and split iHC streams) and room for 128 sequences. TAG names the run (default P128S),
# ENV_EXTRA adds environment variables and CONCS replaces the concurrencies (dfx/pareto_cmds.sh).
. "$(dirname "${BASH_SOURCE[0]}")/../kit_env.sh"
TAG=${TAG:-P128S}
FINAL="TPU_HY4_DFLY_SKIP_DRAFTS=1 TPU_HY4_DFLY_SKIP_BELOW=0 TPU_HY4_DFLY_WEIGHTS=$HY4_KIT/dfx/corr/serve7.safetensors TPU_HY4_DFLY_TREE=1 TPU_HY4_DFLY_TREE_MAX_CONTEXT=4096 TPU_GREEDY_TOP_TOKENS=1 TPU_HY4_SEQUENCE_PARALLEL=1 $ENV_EXTRA"
K7='{"method": "dfly", "num_speculative_tokens": 7}'
export CONCS
SERVE_ARGS="--max-num-seqs 128" TAG=$TAG SPEC="$K7" dfx/session.sh $TAG "$FINAL" dfx/pareto_cmds.sh
