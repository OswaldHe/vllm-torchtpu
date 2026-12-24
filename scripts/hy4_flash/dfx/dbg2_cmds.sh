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

# Code c1, 12 prompts, no warm-up (one request at a time), then identity against D0.
python -I dfx/client.py ${TAG}c1 --conc 1 --n 12 --max-tokens 1024 --tasks code --warmup 0 > $RUN/client_c1.log 2>&1
python -I dfx/same.py dfx/out/D0c1_code.jsonl dfx/out/${TAG}c1_code.jsonl > $RUN/same.log 2>&1
# Then two at a time.
python -I dfx/client.py ${TAG}c2 --conc 2 --n 12 --max-tokens 1024 --tasks code --warmup 0 > $RUN/client_c2.log 2>&1
python -I dfx/same.py dfx/out/D0c1_code.jsonl dfx/out/${TAG}c2_code.jsonl >> $RUN/same.log 2>&1
