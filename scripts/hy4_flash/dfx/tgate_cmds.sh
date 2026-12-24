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

# Tree with the no-branch gate on the dev prompts at c1, then a profiled code run.
W="--task-dir tasks_val --n 20 --max-tokens 512 --tasks code,codenr,json,math,write"
python -I dfx/client.py ${TAG}c1 --conc 1 $W > $RUN/client_c1.log 2>&1
curl -s -X POST localhost:8000/start_profile >/dev/null
python -I dfx/client.py ${TAG}p_c1 --tasks code --n 10 --conc 1 --max-tokens 512 --warmup 0 > $RUN/prof_c1.log 2>&1
curl -s -X POST localhost:8000/stop_profile >/dev/null
sleep 90
