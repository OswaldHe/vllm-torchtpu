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

# DFly server with 34k context for the SparseCore goal (sc2). Usage:
#   serve.sh RUN_DIR [extra vllm args]
# Env: SRC=<tree>/src serves another checkout (PYTHONPATH ahead of the
# editable install); TPU_HY4_INDEXPOOL_SC_SHARE etc. pass through.
. "$(dirname "${BASH_SOURCE[0]}")/../kit_env.sh"
RUN=$(realpath -m "$1"); shift
if [ -n "$SRC" ]; then export PYTHONPATH=$SRC; fi
exec $HY4_KIT/dfly/serve_env.sh "$RUN" --max-model-len 34816 "$@"
