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

# After the K13 dump: train the K13 correction (chip 0) and reproduce the K7 one with the repo script
# (chip 1), then check the committed dump hook (src_hook = becd3c65) in a short serving run.
. "$(dirname "${BASH_SOURCE[0]}")/../kit_env.sh"
cd $HY4_KIT
while pgrep -f 'after_corr.sh|tdump13_drive.sh' > /dev/null; do sleep 30; done
source $VLLM_VENV/bin/activate
export PYTHONWARNINGS=ignore TPU_PROCESS_BOUNDS=1,1,1 TPU_CHIPS_PER_PROCESS_BOUNDS=1,1,1
CK=$(ls -d ~/.cache/huggingface/hub/models--tencent--Hy4-flash-FP8/snapshots/*/)
echo "$(date +%H:%M) training"
TPU_VISIBLE_CHIPS=0 python -I dfx/train_corr.py dfx/runs/TD13 --k 13 --epochs 1 --lr 1.5e-4 \
  --save dfx/corr/k13_lr15.npz --final > dfx/corr/k13_lr15.log 2>&1 &
TPU_VISIBLE_CHIPS=1 python $VLLM_REPO/scripts/hy4_flash_train_dfly_correction.py --checkpoint $CK \
  --dump dfx/runs/TD7tr/dump dfx/runs/TD7b/dump --out dfx/corr/repro7.safetensors > dfx/corr/repro7.log 2>&1 &
wait
echo "$(date +%H:%M) trained"
S=$HY4_KIT/dfx/snap
mkdir -p dfx/runs/HK
SRC=$S/src_hook SPEC='{"method": "dfly", "num_speculative_tokens": 7}' TAG=HK bash dfx/session.sh HK \
  "TPU_HY4_DFLY_SKIP_DRAFTS=1 TPU_HY4_DFLY_SKIP_BELOW=0 TPU_HY4_DFLY_DUMP=$HY4_KIT/dfx/runs/HK/hd" dfx/hook_cmds.sh
