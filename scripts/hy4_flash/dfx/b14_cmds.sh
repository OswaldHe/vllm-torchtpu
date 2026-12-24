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

# Bucket-14 feasibility: c1 held-out code (30) and jsonx (30), then a short c8 code run.
W="--task-dir tasks_holdout --warmup-file dfx/tasks_holdout/warm.jsonl --max-tokens 1024"
python -I dfx/client.py ${TAG}c1 --conc 1 --n 30 --tasks code,jsonx $W > $RUN/client_c1.log 2>&1
python -I dfx/client.py ${TAG}c8 --conc 8 --n 32 --tasks code $W > $RUN/client_c8.log 2>&1
