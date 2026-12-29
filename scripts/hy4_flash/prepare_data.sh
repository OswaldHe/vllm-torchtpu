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

# Downloads every dataset the kit reads, at the revisions the measurements
# used, cuts the sonnet benchmark slices, builds the prompt sets and the
# agentic replay's token pool, and fetches the retrained drafter correction.
# Everything goes under $HY4_KIT.
# Usage: prepare_data.sh
# The correction is published at
# https://huggingface.co/OswaldHe123/hy4-flash-drafter.
set -euo pipefail
# shellcheck source=/dev/null
. "$(dirname "${BASH_SOURCE[0]}")/kit_env.sh"
cd "$HY4_KIT"
PY="$VLLM_VENV/bin/python"
mkdir -p data

fetch() { # REPO REVISION PATTERN...
  local repo=$1 rev=$2
  shift 2
  "$PY" -I -c '
import sys
from huggingface_hub import snapshot_download
repo, rev, out, *patterns = sys.argv[1:]
print(snapshot_download(repo, repo_type="dataset", revision=rev, local_dir=out,
                        allow_patterns=patterns))
' "$repo" "$rev" "data/${repo/\//__}" "$@"
}
fetch TIGER-Lab/MMLU-Pro b189ec765aa7ed75c8acfea42df31fdae71f97be 'data/*.parquet' README.md
fetch allenai/ai2_arc 210d026faf9955653af8916fad021475a3f00453 'ARC-Challenge/*.parquet' 'ARC-Easy/*.parquet' README.md
fetch toloka/u-math 7210f97b3f21122c3a90126935e966ca7d8951b6 'data/test-*.parquet' README.md
fetch openai/openai_humaneval 7dce6050a7d6d172f3cc5c32aa97f52fa1a2e544 '*.parquet' README.md
fetch NousResearch/json-mode-eval 312078d65c9b82aba85d82dca527095d26a3a7fa '*.parquet' README.md
fetch HuggingFaceH4/no_robots e6f9a4ac5c37faeb744ba9ecf0473184d7f8105b '*.parquet' README.md
fetch google-research-datasets/mbpp 4bb6404fdc6cacfda99d4ac4205087b89d32030c 'full/*.parquet'
fetch iamtarun/python_code_instructions_18k_alpaca 7cae181e29701a8663a07a3ea43c8e105b663ba1 '*.parquet' README.md
fetch EdinburghNLP/xsum 7d4d486c2f8ef850b1a11aead99b894ff3dd7da9 'data/test-*.parquet'
fetch wmt/wmt16 41d8a4013aa1489f28fea60ec0932af246086482 'de-en/validation-*.parquet' 'de-en/test-*.parquet'
fetch rajpurkar/squad 7b6d24c440a36b6815f21b70d25016731768db1f 'plain_text/validation-*.parquet'

# Text files from GitHub, checked against the copies the measurements used.
get() { # URL OUT SHA256
  mkdir -p "$(dirname "$2")"
  curl -sSfL -o "$2" "$1"
  echo "$3  $2" | sha256sum -c -
}
get https://raw.githubusercontent.com/hemingkx/Spec-Bench/refs/heads/main/data/spec_bench/question.jsonl \
  data/spec_bench_dl/question.jsonl 4b6d33e79484f9841c487ee87d1cf6aa8c6066f61d5d482ff09e5a007fafdf04
get https://raw.githubusercontent.com/vllm-project/vllm/v0.10.0/benchmarks/sonnet.txt \
  data/sonnet_src/sonnet.txt d58663195ba6780da5f029b920c7ac00cad1e435ee1df7e03bf9ec2470f8dea4

# Sonnet slices for `vllm bench serve --dataset-name custom`: seed 0 for the
# concurrency sweeps, seeds 7 and 11 for the second path's context checks.
mkdir -p data/sonnet
slices() { # SEED NUM_PROMPTS SUFFIX ISL...
  local seed=$1 n=$2 suffix=$3
  shift 3
  for isl in "$@"; do
    "$PY" -I -m vllm.benchmarks.datasets.create_txt_slices_dataset \
      --input data/sonnet_src/sonnet.txt \
      --output "data/sonnet/sonnet_isl${isl}_osl1024${suffix}.jsonl" \
      --tokenizer tencent/Hy4-flash-FP8 --trust-remote-code \
      --num-prompts "$n" --input-len "$isl" --output-len 1024 --seed "$seed"
  done
}
slices 0 320 "" 1024 8192 16384 32768
slices 7 16 _seed7 8192 32768
slices 11 16 _seed11 3584 8192 16384 32768

# Prompt sets (dfx/tasks*/), each a fixed choice of dataset rows.
"$PY" -I dfx/make_tasks.py
"$PY" -I dfx/make_holdout.py
# No held-out JSON prompts exist: the held-out runs' json set is json-mode-eval's
# 100 prompts, which earlier tuning used.
cp dfx/tasks/json.jsonl dfx/tasks_holdout/json.jsonl
"$PY" -I dfx/make_fresh.py
for n in 2 3 4 5; do "$PY" -I dfx/make_fresh2.py "$n"; done
"$PY" -I dfx/make_specbench.py
"$PY" -I dfx/make_train.py
"$PY" -I dfx/make_val.py

# SemiAnalysis's Claude Code traces for the agentic replay (dfx/agentic_replay.py),
# and its token pool: the installed vLLM's Python source, tokenized.
mkdir -p data/agentx
"$PY" -I -c '
import sys
from huggingface_hub import hf_hub_download
print(hf_hub_download("semianalysisai/cc-traces-weka-062126", "traces.jsonl", repo_type="dataset",
                      revision="23f152f6f0f9399a85901b89a6458def0ef16729", local_dir=sys.argv[1]))
' data/agentx
echo "29b6a19e751ff5230771519aab755f80a0f43a4ba9cf96b72d3a6a437ec99276  data/agentx/traces.jsonl" | sha256sum -c -
VLLM_PKG=$("$PY" -I -c 'import importlib.util; print(importlib.util.find_spec("vllm").submodule_search_locations[0])')
TOKENIZER=$("$PY" -I -c '
from huggingface_hub import hf_hub_download
print(hf_hub_download("tencent/Hy4-flash-FP8", "tokenizer.json",
                      revision="8ae0de2741c06143d5f6132f980c52cc46abf287"))
')
"$PY" -I dfx/agentic_pool.py "$VLLM_PKG" "$TOKENIZER" data/agentx/vllm034_py.u32
echo "aa4692d1aed2cd14449a557a3d5656bff8e1716a65943e77b51c5d6acc09aee9  data/agentx/vllm034_py.u32" | sha256sum -c -

# The retrained hidden correction that the dfly_weights setting loads.
mkdir -p dfx/corr
"$PY" -I -c '
import shutil, sys
from huggingface_hub import hf_hub_download
path = hf_hub_download(
    "OswaldHe123/hy4-flash-drafter",
    "hidden_correction_k7.safetensors",
    revision="f29c63b649651561696d35a665a586656225b30a",
)
shutil.copy(path, sys.argv[1])
' dfx/corr/serve7.safetensors.tmp
mv dfx/corr/serve7.safetensors.tmp dfx/corr/serve7.safetensors
echo "4ee0e1fd04f4ac208fccd88be885b6b82d55e6b559dff0d8fe28c7109cdc1cda  dfx/corr/serve7.safetensors" | sha256sum -c -
