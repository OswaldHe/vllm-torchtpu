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

# Usage: dfx/summ.sh RUN...  — per-task lines of each run's clients
for r in "$@"; do echo "== $r $(tail -1 dfx/runs/$r/smoke.log 2>/dev/null)"; for c in c1 c8; do grep -v -i 'warn\|tcmalloc' dfx/runs/$r/client_$c.log 2>/dev/null | grep ' out '; done; done
