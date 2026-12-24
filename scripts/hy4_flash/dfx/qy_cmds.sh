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

# Tree-at-every-concurrency check on tasks_fresh3: c1 (40 prompts a task) for output identity, then c8 (100 prompts a
# task), 1,024 tokens, no_think.
. "$(dirname "${BASH_SOURCE[0]}")/../kit_env.sh"
cd $HY4_KIT
W="--task-dir tasks_fresh3 --warmup-file dfx/tasks_fresh3/warm.jsonl --max-tokens 1024 --tasks code3,summ3,trans3,reason3"
python -I dfx/client.py ${TAG}c1 --conc 1 --n 40 $W > $RUN/client_c1.log 2>&1
python -I dfx/client.py ${TAG}c8 --conc 8 --n 100 $W > $RUN/client_c8.log 2>&1
