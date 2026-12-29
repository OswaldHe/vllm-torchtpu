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
# Agentic replay with prefix caching and the host KV offload connector
# (TPURaidenOffloadingConnector, CPU_BYTES host bytes over all ranks), otherwise the server
# of agentic_drive.sh's caching run. The output check empties the device prefix cache before
# each turn, so every history after the first comes back from host memory; its outputs are
# compared with the caching run's. Then the sweep (CONCS, 600 s a point), a new server for
# each point, as the store can't be emptied. Usage: offload_drive.sh TAG  (SRC=DIR serves
# another source tree.)
# HY4_MODE=agent offload_drive.sh TAG is the agent revenue run: serve_hy4.sh's agent mode
# sets the whole server, and the replay is the report's (64 warm-started sessions for
# 750 s, only new input prefilled): CONCS=64 DUR=750
# REPLAY_ARGS="--warm-start 250 --own-replies", no check.
# Without HY4_MODE: CPU_BYTES sets the store's size. The default, 600 GB, is the store of
# the report's Figure 3; it holds 2,724 blocks a rank and pins about 580 GiB of host
# memory. At concurrency 32 the sessions' histories (about 2.4 million tokens) outgrow a
# 400 GB store (1,816 blocks a rank), and its hit rate falls to 0 %. PROMPT_ONLY=false
# also stores each reply's KV, MEM sets --gpu-memory-utilization and 2,048-token
# batches, FLAGS adds server environment.
# shellcheck source=/dev/null
. "$(dirname "${BASH_SOURCE[0]}")/../kit_env.sh"
TAG=$1
FINAL="VLLM_SERVER_DEV_MODE=1 ${FLAGS:-}"
K7='{"method": "dfly", "num_speculative_tokens": 7}'
# No spaces: session.sh splits SERVE_ARGS on whitespace.
KVT='{"kv_connector":"TPURaidenOffloadingConnector","kv_connector_module_path":"vllm_torchtpu.offload.raiden_connector","kv_role":"kv_both","kv_connector_extra_config":{"cpu_bytes_to_use":'"${CPU_BYTES:-600000000000}"',"raiden_controller_port":27801,"raiden_job_name":"hy4-offload","offload_prompt_only":'"${PROMPT_ONLY:-true}"'}}'
export SERVE_ARGS="--max-model-len 131072 --max-num-seqs 64 --enable-prompt-tokens-details --enable-prefix-caching --kv-transfer-config $KVT${MEM:+ --max-num-batched-tokens 2048 --gpu-memory-utilization $MEM}"
export TAG RESET=--reset-cache SPEC="$K7"
if [ "${HY4_MODE:-}" = agent ]; then
  # serve_hy4.sh's agent mode sets the whole server. The replay is the report's: 64
  # warm-started sessions for 750 s, with the server's own replies in the prompts.
  export HY4_MODE CONCS=${CONCS:-64} DUR=${DUR:-750} NO_CHECK=${NO_CHECK-1}
  export REPLAY_ARGS=${REPLAY_ARGS:---warm-start 250 --own-replies}
  export SERVE_ARGS=""
else
  # The caching server of agentic_drive.sh.
  export HY4_SETTINGS='{"profile": "chat", "dfly_weights": "'"$HY4_KIT"'/dfx/corr/serve7.safetensors", "debug": {"dfly_tree": false, "sequence_parallel": false}}'
fi
# The store can't be emptied, so each run gets a new server: the check (NO_CHECK=1 skips
# it), then one per point.
if [ -z "${NO_CHECK:-}" ]; then
  CONCS="" CHECK_ARGS="--check-evict" COMPARE_WITH=bench_hy4/agentic_AGON/check.json \
    dfx/session.sh "$TAG" "$FINAL" dfx/agentic_cmds.sh
fi
for c in ${CONCS:-1 2 4 8 16 32}; do
  CONCS=$c SKIP_CHECK=1 dfx/session.sh "${TAG}_c$c" "$FINAL" dfx/agentic_cmds.sh
done
