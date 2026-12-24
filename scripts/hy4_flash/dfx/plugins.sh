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

# Per-task plugins: the shared retrained correction fine-tuned on one task's requests (lr 5e-5, 1 epoch).
. "$(dirname "${BASH_SOURCE[0]}")/../kit_env.sh"
source $VLLM_VENV/bin/activate
export PYTHONWARNINGS=ignore TPU_PROCESS_BOUNDS=1,1,1 TPU_CHIPS_PER_PROCESS_BOUNDS=1,1,1
run() { TPU_VISIBLE_CHIPS=$1 python -I dfx/train_corr.py dfx/runs/TD7 dfx/runs/TD7b --epochs 1 --lr 5e-5 \
  --load dfx/corr/k7b_base_lr15.npz --only-task $2 --save dfx/corr/plug_$2.npz > dfx/corr/plug_$2.log 2>&1; }
(run 1 code; run 1 json; run 1 math) &
(while pgrep -f train_ttt.py > /dev/null; do sleep 20; done; run 0 codenr; run 0 write) &
wait
