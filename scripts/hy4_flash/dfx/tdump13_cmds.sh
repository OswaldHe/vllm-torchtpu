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

# Drafter-state dumps at K13 (blocks of 14): both training sets at c48, then the held-out sets at c8.
D=$RUN/dump
echo "start $(wc -l < $D.idx 2>/dev/null || echo 0)" > $RUN/bounds.txt
python -I dfx/client.py ${TAG}tr --task-dir tasks_train --tasks code,codenr,json,write,math --n 10000 --conc 48 --max-tokens 768 --warmup 0 > $RUN/client_tr.log 2>&1
echo "train $(wc -l < $D.idx) tasks_train code,codenr,json,write,math" >> $RUN/bounds.txt
python -I dfx/client.py ${TAG}tr2 --task-dir tasks_train2 --tasks code,json,write,math --n 10000 --conc 48 --max-tokens 768 --warmup 0 > $RUN/client_tr2.log 2>&1
echo "train $(wc -l < $D.idx) tasks_train2 code,json,write,math" >> $RUN/bounds.txt
python -I dfx/client.py ${TAG}ho --task-dir tasks_holdout --tasks code,codex,json,jsonx,write --n 100 --conc 8 --max-tokens 1024 --warmup 0 > $RUN/client_ho.log 2>&1
echo "holdout $(wc -l < $D.idx) tasks_holdout code,codex,json,jsonx,write" >> $RUN/bounds.txt
