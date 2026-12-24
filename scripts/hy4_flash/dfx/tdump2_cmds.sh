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

# Drafter-state dump of the second training set at c48.
D=$RUN/dump
echo "tasks_train2 code json write math" > $RUN/tasks.txt
echo "start $(wc -l < $D.idx 2>/dev/null || echo 0)" > $RUN/bounds.txt
python -I dfx/client.py ${TAG}tr --task-dir tasks_train2 --tasks code,json,write,math --n 10000 --conc 48 --max-tokens 768 --warmup 0 > $RUN/client_tr.log 2>&1
echo "train $(wc -l < $D.idx)" >> $RUN/bounds.txt
