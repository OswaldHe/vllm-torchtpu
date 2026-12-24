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

# Smoke, then the three tasks at c1 and c8 (tag from $TAG).
CHAT_EXTRA='{"chat_template_kwargs": {"reasoning_effort": "no_think"}}' python -I smoke_test.py > $RUN/smoke.log 2>&1
python -I dfx/client.py ${TAG}c1 --conc 1 --n 100 --max-tokens 1024 > $RUN/client_c1.log 2>&1
python -I dfx/client.py ${TAG}c8 --conc 8 --n 100 --max-tokens 1024 > $RUN/client_c8.log 2>&1
