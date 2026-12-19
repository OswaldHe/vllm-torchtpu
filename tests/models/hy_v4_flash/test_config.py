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
"""Hy4-Flash config hook: the environment defaults it sets."""

import os

from vllm_torchtpu.models.hy_v4_flash import config


def test_moe_runs_without_sparse_core_by_default(monkeypatch):
    monkeypatch.delenv("USE_MOE_SPARSE_CORE", raising=False)
    config._default_tensorcore_only()
    assert os.environ["USE_MOE_SPARSE_CORE"] == "0"


def test_explicit_sparse_core_setting_wins(monkeypatch):
    monkeypatch.setenv("USE_MOE_SPARSE_CORE", "1")
    config._default_tensorcore_only()
    assert os.environ["USE_MOE_SPARSE_CORE"] == "1"
