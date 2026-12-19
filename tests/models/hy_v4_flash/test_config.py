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
"""Hy4-Flash config hook: the settings it checks and the ones it names."""

import pytest

from vllm_torchtpu.models.hy_v4_flash import config


@pytest.mark.parametrize(
    ("nope", "rope"),
    [("sparsecore", "tensorcore"), ("tensorcore", "sparsecore"), (None, None)],
)
def test_rejects_a_cache_layout_the_kernels_cannot_read(monkeypatch, nope, rope):
    for name, value in (
        ("TPU_SPARSE_MLA_NOPE_LAYOUT", nope),
        ("TPU_SPARSE_MLA_ROPE_LAYOUT", rope),
    ):
        if value is None:
            monkeypatch.delenv(name, raising=False)
        else:
            monkeypatch.setenv(name, value)
    with pytest.raises(ValueError, match="TPU_SPARSE_MLA_NOPE_LAYOUT=tensorcore"):
        config._check_cache_layout()


def test_accepts_the_tensorcore_cache_layout(monkeypatch):
    monkeypatch.setenv("TPU_SPARSE_MLA_NOPE_LAYOUT", "tensorcore")
    monkeypatch.setenv("TPU_SPARSE_MLA_ROPE_LAYOUT", "tensorcore")
    config._check_cache_layout()


@pytest.mark.parametrize(
    ("skip", "sparse_core", "named"),
    [
        (None, None, ["TPU_MOE_SKIP_PADDED_TOKENS=1", "USE_MOE_SPARSE_CORE=0"]),
        ("1", "1", ["USE_MOE_SPARSE_CORE=0"]),
        ("0", "0", ["TPU_MOE_SKIP_PADDED_TOKENS=1"]),
        ("1", "0", []),
    ],
)
def test_names_the_missing_moe_settings(monkeypatch, skip, sparse_core, named):
    for name, value in (
        ("TPU_MOE_SKIP_PADDED_TOKENS", skip),
        ("USE_MOE_SPARSE_CORE", sparse_core),
    ):
        if value is None:
            monkeypatch.delenv(name, raising=False)
        else:
            monkeypatch.setenv(name, value)
    warnings = []
    monkeypatch.setattr(
        config.logger, "warning_once", lambda msg, *a: warnings.append(msg % a)
    )
    config._warn_on_slower_moe_settings()
    assert len(warnings) == (1 if named else 0)
    for setting in named:
        assert setting in warnings[0]
