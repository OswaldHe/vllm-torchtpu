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

# Debug: T7 as served, then with random tokens in the padding rows after a lone window.
. "$(dirname "${BASH_SOURCE[0]}")/../kit_env.sh"
D=$HY4_KIT/dfx/snap
W="--task-dir tasks_val --n 20 --max-tokens 512 --tasks json,math"
rm -f $D/PADNOISE
python -I dfx/client.py ${TAG}c1 --conc 1 $W > $RUN/client_c1.log 2>&1
touch $D/PADNOISE
python -I dfx/client.py ${TAG}Pc1 --conc 1 $W > $RUN/client_P.log 2>&1
rm -f $D/PADNOISE
