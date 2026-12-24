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

# The paths the kit's scripts use, sourced by each of them. Set any of these
# in the environment to override it:
#   HY4_KIT    this directory, where data, prompt sets and results also go
#   VLLM_REPO  the vllm-torchtpu checkout to serve (default: two levels up)
#   VLLM_VENV  its virtual environment (default: $VLLM_REPO/.venv)
HY4_KIT=${HY4_KIT:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}
VLLM_REPO=${VLLM_REPO:-$(cd "$HY4_KIT/../.." && pwd)}
VLLM_VENV=${VLLM_VENV:-$VLLM_REPO/.venv}
export HY4_KIT VLLM_REPO VLLM_VENV
