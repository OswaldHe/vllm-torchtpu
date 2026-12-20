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
"""Hy4-Flash configs: the HF config registration and the vLLM config hook."""

from types import SimpleNamespace

import pytest
from transformers import AutoConfig

from vllm_torchtpu.models.hy_v4_flash import config, entry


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
        entry._check_cache_layout()


def test_accepts_the_tensorcore_cache_layout(monkeypatch):
    monkeypatch.setenv("TPU_SPARSE_MLA_NOPE_LAYOUT", "tensorcore")
    monkeypatch.setenv("TPU_SPARSE_MLA_ROPE_LAYOUT", "tensorcore")
    entry._check_cache_layout()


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
        entry.logger, "warning_once", lambda msg, *a: warnings.append(msg % a)
    )
    entry._warn_on_slower_moe_settings()
    assert len(warnings) == (1 if named else 0)
    for setting in named:
        assert setting in warnings[0]


def test_transformers_reads_the_checkpoint_model_type_with_the_tpu_config():
    config.register_hy_v4_flash_config()
    made = AutoConfig.for_model(
        "hy_v4_flash",
        text_config={"layer_types": ["sparse", "sliding_attention"]},
    )
    assert isinstance(made, config.HYV4FlashConfig)
    assert made.get_text_config().layer_types == [
        config.SPARSE_ATTENTION,
        config.SLIDING_ATTENTION,
    ]


@pytest.mark.parametrize("limit", [None, 10.0])
def test_text_config_keeps_the_swiglu_limit(limit):
    text = {} if limit is None else {"swiglu_limit": limit}
    assert config.HYV4FlashConfig(text_config=text).text_config.swiglu_limit == limit


def test_overrides_name_the_model_at_the_top_level():
    """A draft's (or `--hf-overrides`') architectures replace the model's;
    other keys the backbone has go to the backbone."""
    made = config.HYV4FlashConfig(text_config={})
    made.update({"architectures": ["Draft"], "swiglu_limit": 7.0, "extra": 1})
    assert made.architectures == ["Draft"]
    assert made.text_config.swiglu_limit == 7.0
    assert made.extra == 1


def _spec_config(custom_method, async_scheduling):
    spec = None
    if custom_method is not False:
        spec = SimpleNamespace(custom_method=custom_method)
    return SimpleNamespace(
        speculative_config=spec,
        scheduler_config=SimpleNamespace(async_scheduling=async_scheduling),
    )


@pytest.mark.parametrize("method", [None, "dflash"])
def test_speculates_only_with_the_dfly_drafter(method):
    with pytest.raises(ValueError, match="only with its DFly drafter"):
        entry._check_speculative_decoding(_spec_config(method, None))


def test_dfly_turns_async_scheduling_off_unless_asked_for():
    """The Engram reads the drafts from the host's token history."""
    vllm_config = _spec_config("dfly", None)
    entry._check_speculative_decoding(vllm_config)
    assert vllm_config.scheduler_config.async_scheduling is False

    with pytest.raises(ValueError, match="--no-async-scheduling"):
        entry._check_speculative_decoding(_spec_config("dfly", True))


def test_leaves_async_scheduling_alone_without_speculation():
    vllm_config = _spec_config(False, None)
    entry._check_speculative_decoding(vllm_config)
    assert vllm_config.scheduler_config.async_scheduling is None
