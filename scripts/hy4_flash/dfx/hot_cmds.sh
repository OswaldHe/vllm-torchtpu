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

# Tree vs T7 confirmation: held-out, fresh and Spec-Bench sets, c1 then c8 each (n 100, 1024 tokens).
H="--task-dir tasks_holdout --warmup-file dfx/tasks_holdout/warm.jsonl --n 100 --max-tokens 1024 --tasks codex,jsonx,code,write"
F="--task-dir tasks_fresh --warmup-file dfx/tasks_fresh/warm.jsonl --n 100 --max-tokens 1024 --tasks codex,jsonx,write"
S="--task-dir tasks_specbench --warmup-file dfx/tasks_specbench/warm.jsonl --n 100 --max-tokens 1024 --tasks translation,summarization,qa,math_reasoning,rag,mt_bench"
for set in H F S; do
  eval W=\$$set
  python -I dfx/client.py ${TAG}${set}c1 --conc 1 $W > $RUN/client_${set}c1.log 2>&1
  python -I dfx/client.py ${TAG}${set}c8 --conc 8 $W > $RUN/client_${set}c8.log 2>&1
done
# After the held-out runs: a profiled dev run (tasks_val code, c1), captures in $RUN/prof.
curl -s -X POST localhost:8000/start_profile >/dev/null
python -I dfx/client.py ${TAG}p_c1 --task-dir tasks_val --tasks code --n 6 --conc 1 --max-tokens 256 --warmup 0 > $RUN/prof_c1.log 2>&1
curl -s -X POST localhost:8000/stop_profile >/dev/null
sleep 90
ls -R $RUN/prof | head -20 > $RUN/prof_list.txt
