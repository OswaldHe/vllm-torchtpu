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

# Once the trained-correction evaluation ends: the chosen correction's one-time offline score on the TD7
# held-out segment (pre-registered), then the K13 dump.
. "$(dirname "${BASH_SOURCE[0]}")/../kit_env.sh"
while pgrep -f corr_drive.sh > /dev/null; do sleep 30; done
source $VLLM_VENV/bin/activate
TPU_VISIBLE_CHIPS=0 TPU_PROCESS_BOUNDS=1,1,1 TPU_CHIPS_PER_PROCESS_BOUNDS=1,1,1 PYTHONWARNINGS=ignore \
  python -I dfx/train_corr.py dfx/runs/TD7 --epochs 0 --load dfx/corr/k7b_base_lr15.npz --final \
  > dfx/corr/k7b_base_lr15_final.log 2>&1
bash dfx/tdump13_drive.sh
