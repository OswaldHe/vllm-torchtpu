#!/bin/bash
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

# Prints "drafts draft_tokens accepted pos0..pos4" from the server's counters.
m=$(curl -s localhost:8000/metrics)
v() { echo "$m" | grep -E "^$1" | awk '{print $2}' | paste -sd' '; }
echo "$(v 'vllm:spec_decode_num_drafts_total\{') $(v 'vllm:spec_decode_num_draft_tokens_total\{') $(v 'vllm:spec_decode_num_accepted_tokens_total\{') $(v 'vllm:spec_decode_num_accepted_tokens_per_pos_total\{')"
