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

# Profiled code c1 (10 prompts) and c8 (24 prompts); captures go to $RUN/prof/NAME_*.
prof() {
  NAME=$1; shift
  curl -s -X POST localhost:8000/start_profile >/dev/null
  python -I dfx/client.py ${TAG}p_$NAME "$@" --warmup 0 > $RUN/prof_$NAME.log 2>&1
  curl -s -X POST localhost:8000/stop_profile >/dev/null
  sleep 60
  for d in $RUN/prof/*; do
    b=$(basename $d)
    case $b in *_*_*) ;; decode_only|prefill_only|prefill_heavy|balanced|decode_heavy) mv $d $RUN/prof/${NAME}_$b ;; esac
  done
}
prof c1 --tasks code --n 10 --conc 1 --max-tokens 512
prof c8 --tasks code --n 24 --conc 8 --max-tokens 512
ls $RUN/prof
