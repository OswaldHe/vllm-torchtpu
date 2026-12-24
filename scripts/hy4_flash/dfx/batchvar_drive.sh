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
# Batch variance of the probe server (probe_drive.sh's setup): the agentic output check one
# request at a time and in batches of 4 identical copies (32 tokens a step, where the DSA
# layers compact the verify windows on the SparseCores). Usage: batchvar_drive.sh TAG ["ENV=..."]
. "$(dirname "${BASH_SOURCE[0]}")/../kit_env.sh"
TAG=$1; EXTRA=${2:-}
FINAL="TPU_HY4_DFLY_SKIP_DRAFTS=1 TPU_HY4_DFLY_SKIP_BELOW=0 TPU_HY4_DFLY_WEIGHTS=$HY4_KIT/dfx/corr/serve7.safetensors VLLM_SERVER_DEV_MODE=1"
K7='{"method": "dfly", "num_speculative_tokens": 7}'
cat > $HY4_KIT/dfx/runs/batchvar_cmds_$TAG.sh <<CMDS
cd \$HY4_KIT
R=bench_hy4/agentic_$TAG; mkdir -p \$R
P=(python3 -I dfx/agentic_replay.py --traces data/agentx/traces.jsonl --pool data/agentx/vllm034_py.u32 --max-context 131072 --reset-cache)
"\${P[@]}" --check-sessions 3 --check-turns 8 --out \$R/check.json > \$R/check.log 2>&1
"\${P[@]}" --check-sessions 3 --check-turns 8 --check-copies 4 --out \$R/check_x4.json > \$R/check_x4.log 2>&1
echo "lone vs batched:" >> \$RUN/batchvar.log
"\${P[@]}" --compare \$R/check.json \$R/check_x4.json >> \$RUN/batchvar.log 2>&1
CMDS
SERVE_ARGS="--max-model-len 131072 --max-num-seqs 128 --enable-prompt-tokens-details --enable-prefix-caching" \
  TAG=$TAG SPEC="$K7" dfx/session.sh "BV_$TAG" "$FINAL $EXTRA" $HY4_KIT/dfx/runs/batchvar_cmds_$TAG.sh
