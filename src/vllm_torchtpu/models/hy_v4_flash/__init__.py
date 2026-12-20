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
"""Tencent Hy4-Flash (text) on TPU.

Kept import-free: ``register()`` runs at plugin load in every process, and the
registry imports ``model`` lazily by its module path. The HF config class,
which needs transformers, is registered by a `plugin_load` patch
(`config.register_hy_v4_flash_config`).
"""

_ARCHITECTURES = ("HYV4FlashForConditionalGeneration", "HYV4FlashForCausalLM")
# The DFly drafter's model (`dfly.py`); `dfly_config.DRAFT_ARCHITECTURE`, which
# imports vLLM.
_DRAFT_ARCHITECTURE = "HYV4FlashDFlyForCausalLM"


def register() -> None:
    from vllm.model_executor.models import ModelRegistry
    from vllm.model_executor.models.config import MODELS_CONFIG_MAP

    from vllm_torchtpu.models.hy_v4_flash.entry import TPUHYV4FlashConfig
    from vllm_torchtpu.runner.model_adapters import register_model_adapter
    from vllm_torchtpu.spec_decode.proposer_registry import register_draft_proposer

    for architecture in _ARCHITECTURES:
        ModelRegistry.register_model(
            architecture,
            "vllm_torchtpu.models.hy_v4_flash.model:HYV4FlashForCausalLM",
        )
        MODELS_CONFIG_MAP[architecture] = TPUHYV4FlashConfig
    register_model_adapter(_ARCHITECTURES, _make_hooks, _setup_runner)
    ModelRegistry.register_model(
        _DRAFT_ARCHITECTURE,
        "vllm_torchtpu.models.hy_v4_flash.dfly:HYV4FlashDFlyForCausalLM",
    )
    register_draft_proposer([_DRAFT_ARCHITECTURE], _make_dfly_proposer)


def _make_dfly_proposer(runner, vllm_config):
    from vllm_torchtpu.models.hy_v4_flash.dfly_proposer import DFlyProposer

    return DFlyProposer(runner, vllm_config)


def _make_hooks(runner):
    del runner
    from vllm_torchtpu.models.hy_v4_flash.hooks import HYV4FlashHooks

    return HYV4FlashHooks()


def _setup_runner(vllm_config) -> None:
    del vllm_config
    from vllm_torchtpu.models.hy_v4_flash.hooks import register_cache_key

    register_cache_key()
