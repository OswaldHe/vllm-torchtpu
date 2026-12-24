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

# The fixed second-path step on the dev validation prompts at c1 (same set as DT7).
. "$(dirname "${BASH_SOURCE[0]}")/../kit_env.sh"
W="--task-dir tasks_val --n 20 --max-tokens 512 --tasks code,codenr,json,math,write"
python -I dfx/client.py ${TAG}c1 --conc 1 $W > $RUN/client_c1.log 2>&1
# Debug pass: the second path forced equal to the first and forced to win.
F=$HY4_KIT/dfx/snap/FORCE_WIN
touch $F
python -I dfx/client.py ${TAG}Wc1 --conc 1 --task-dir tasks_val --n 2 --max-tokens 64 --tasks json > $RUN/client_W.log 2>&1
rm -f $F
