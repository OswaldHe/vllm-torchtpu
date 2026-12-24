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

# Usage: sc2/suite.sh RUN TAG [evals]
# Against the server on :8000: smoke test, temperature-0.9 matrix, Spec-Bench
# (greedy c1/c32, temperature 0.9 c32), temperature-0.9 profiles; with
# "evals", ARC, U-MATH and MMLU-Pro into RUN/evals.
. "$(dirname "${BASH_SOURCE[0]}")/../kit_env.sh"
RUN=$1; TAG=$2
cd $HY4_KIT
source $VLLM_VENV/bin/activate
CHAT_EXTRA='{"chat_template_kwargs": {"reasoning_effort": "no_think"}}' python -I smoke_test.py > $RUN/smoke.log 2>&1
tail -1 $RUN/smoke.log
sc2/bench.sh $TAG > $RUN/bench.log 2>&1
dfly/bench_specbench.sh 1 80 ${TAG} > $RUN/specbench_c1.log 2>&1
dfly/bench_specbench.sh 32 480 ${TAG} > $RUN/specbench_c32.log 2>&1
dfly/bench_specbench.sh 32 480 ${TAG}t9 512 0.9 > $RUN/specbench_c32_t9.log 2>&1
sc2/prof.sh $RUN t9_v1k_c32 1024 32 32 256 0.9 > /dev/null 2>&1
sc2/prof.sh $RUN t9_v1k_c1 1024 1 2 256 0.9 > /dev/null 2>&1
if [ "$3" = evals ]; then
  mkdir -p $RUN/evals
  for t in arc umath mmlu_pro; do
    EVAL_OUT=$RUN/evals python -I evals.py $t --concurrency 64 > $RUN/evals/$t.log 2>&1
  done
fi
echo SUITE_DONE
