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
"""HF configs and the vLLM config hook for Tencent Hy4-Flash (text only).

The checkpoint's `config.json` is multimodal (`model_type: hy_v4_flash`, a
`text_config` and a `vision_config`); the pinned vLLM has no class for it.
`HYV4FlashConfig` keeps the top level and its `text_config`, and drops the
vision tower, which this TPU port does not serve.
"""

from __future__ import annotations

import os
from typing import TYPE_CHECKING, Any

from transformers import PretrainedConfig
from vllm.model_executor.models.config import VerifyAndUpdateConfig

from vllm_torchtpu.logger import init_logger

if TYPE_CHECKING:
    from vllm.config import VllmConfig

logger = init_logger(__name__)

SPARSE_ATTENTION = "deepseek_sparse_attention"
SLIDING_ATTENTION = "sliding_attention"
_SPARSE_ALIASES = frozenset(
    {"sparse", "sparse_attention", "indexed_attention", SPARSE_ATTENTION}
)


class HYV4FlashTextConfig(PretrainedConfig):
    """The text backbone's fields, as `text_config` stores them.

    `model_type` is `hy_v4` so vLLM treats the backbone as an MLA model (its
    KV head size is `kv_lora_rank + qk_rope_head_dim`). The per-layer-type
    RoPE parameters move to `layer_rope_parameters`; `rope_parameters` keeps
    one flat entry for code that expects a single RoPE.
    """

    model_type = "hy_v4"

    def __init__(self, **kwargs: Any) -> None:
        rope = kwargs.pop("rope_parameters", None) or {}
        kwargs.pop("quantization_config", None)
        # The checkpoint's text_config says `hy_v4_flash`; keep the class's.
        kwargs.pop("model_type", None)
        super().__init__(**kwargs)
        layer_types = [
            SPARSE_ATTENTION if kind in _SPARSE_ALIASES else kind
            for kind in (getattr(self, "layer_types", None) or [])
        ]
        self.layer_types = layer_types
        nested = {k: v for k, v in rope.items() if isinstance(v, dict)}
        if not nested:
            nested = {kind: rope for kind in set(layer_types)}
        self.layer_rope_parameters = {
            (SPARSE_ATTENTION if kind in _SPARSE_ALIASES else kind): dict(value)
            for kind, value in nested.items()
        }
        first = next(iter(self.layer_rope_parameters.values()), {})
        self.rope_parameters = {
            "rope_type": first.get("rope_type", "default"),
            "rope_theta": float(first.get("rope_theta", 10000.0)),
        }

    def rope_theta_for_layer(self, layer_idx: int) -> float:
        parameters = self.layer_rope_parameters.get(self.layer_types[layer_idx], {})
        if parameters.get("rope_type", "default") != "default":
            raise ValueError("Hy4-Flash on TPU supports only default RoPE")
        return float(parameters.get("rope_theta", 10000.0))

    def is_window_layer(self, layer_idx: int) -> bool:
        return self.layer_types[layer_idx] == SLIDING_ATTENTION


class HYV4FlashConfig(PretrainedConfig):
    """Top-level Hy4-Flash config: architectures plus the text backbone."""

    model_type = "hy_v4_flash"

    def __init__(self, text_config: dict | None = None, **kwargs: Any) -> None:
        kwargs.pop("vision_config", None)
        text = dict(text_config or {})
        quantization = text.pop("quantization_config", None) or kwargs.pop(
            "quantization_config", None
        )
        # PretrainedConfig validation reads get_text_config() in __init__.
        self.text_config = HYV4FlashTextConfig(**text)
        super().__init__(**kwargs)
        if quantization is not None:
            self.quantization_config = quantization
        if not getattr(self, "architectures", None):
            self.architectures = ["HYV4FlashForCausalLM"]

    def get_text_config(self, *args: Any, **kwargs: Any) -> PretrainedConfig:
        del args, kwargs
        return self.__dict__.get("text_config", self)

    def update(self, config_dict: dict[str, Any]) -> None:
        """Apply overrides (such as `--hf-overrides`) to the text backbone
        for the keys it has, and to the top level for the rest."""
        text = self.__dict__.get("text_config")
        rest = {}
        for key, value in config_dict.items():
            if text is not None and hasattr(text, key):
                setattr(text, key, value)
            else:
                rest[key] = value
        super().update(rest)

    def to_dict(self) -> dict[str, Any]:
        output = super().to_dict()
        output["text_config"] = self.text_config.to_dict()
        return output


def register_hy_v4_flash_config() -> None:
    """Make vLLM read `model_type: hy_v4_flash` with `HYV4FlashConfig`."""
    from vllm.transformers_utils.config import _CONFIG_REGISTRY

    existing = _CONFIG_REGISTRY.get(HYV4FlashConfig.model_type)
    if existing is not None and existing is not HYV4FlashConfig:
        logger.warning(
            "Replacing the config class for model_type %r (%r) with the TPU "
            "Hy4-Flash config",
            HYV4FlashConfig.model_type,
            existing,
        )
    _CONFIG_REGISTRY[HYV4FlashConfig.model_type] = HYV4FlashConfig


class TPUHYV4FlashConfig(VerifyAndUpdateConfig):
    """Rejects or adjusts the engine options the TPU Hy4-Flash port needs.

    - Engram hashes the n-grams that end at each scheduled token on the host
      before the step's forward, so the step's token ids must be on the host:
      async scheduling, which leaves the previous step's sampled token on the
      device, is turned off.
    - The compressed indexer and Engram keep no per-block state that prefix
      caching could share, so prefix caching is turned off.
    - Only tensor parallelism (with or without expert parallelism) on one
      host is supported.
    """

    @staticmethod
    def verify_and_update_config(vllm_config: VllmConfig) -> None:
        scheduler = vllm_config.scheduler_config
        if scheduler.async_scheduling:
            logger.warning(
                "Hy4-Flash: Engram hashes the step's tokens on the host; "
                "turning async scheduling off."
            )
            scheduler.async_scheduling = False
        cache = vllm_config.cache_config
        if cache.enable_prefix_caching:
            logger.warning("Hy4-Flash: turning prefix caching off.")
            cache.enable_prefix_caching = False
        parallel = vllm_config.parallel_config
        if parallel.pipeline_parallel_size != 1:
            raise ValueError("Hy4-Flash on TPU does not support pipeline parallelism")
        if parallel.data_parallel_size != 1:
            raise ValueError("Hy4-Flash on TPU does not support data parallelism")
        for name in ("prefill_context_parallel_size", "decode_context_parallel_size"):
            if getattr(parallel, name, 1) != 1:
                raise ValueError(f"Hy4-Flash on TPU requires {name}=1")
        if vllm_config.speculative_config is not None:
            raise ValueError("Hy4-Flash on TPU does not support speculative decoding")
        text = vllm_config.model_config.hf_text_config
        tp = parallel.tensor_parallel_size
        for name in ("num_attention_heads", "swa_num_attention_heads"):
            if getattr(text, name) % tp:
                raise ValueError(f"{name} must be divisible by tensor_parallel_size")
        heads = (text.engram_max_ngram_size - 1) * text.engram_n_head_per_ngram
        if text.engram_layer_ids and tp > heads:
            raise ValueError("Engram needs at least one hash head per TP rank")
        _default_sparse_mla_layout()


def _default_sparse_mla_layout() -> None:
    """Use the TensorCore sparse-MLA cache layout on chips whose SparseCore
    cannot run the native gather (it needs 16 lanes; v6e has 8).

    Runs before the engine processes start, so they inherit the variables;
    explicit settings win.
    """
    from jax.experimental.pallas import tpu as pltpu

    from vllm_torchtpu import envs
    from vllm_torchtpu.kernels.mla.sparse import native_sc_gather
    from vllm_torchtpu.tpu_info import get_chip_version

    chip = get_chip_version()
    sparse_core = pltpu.get_tpu_info_for_chip(chip, 1).sparse_core
    if sparse_core is not None and sparse_core.num_lanes == native_sc_gather.NUM_LANES:
        return
    for name in ("TPU_SPARSE_MLA_NOPE_LAYOUT", "TPU_SPARSE_MLA_ROPE_LAYOUT"):
        os.environ.setdefault(name, "tensorcore")
    logger.info(
        "Hy4-Flash: %s has no 16-lane SparseCore; sparse MLA caches use the "
        "%s/%s layouts.",
        chip.value,
        envs.TPU_SPARSE_MLA_NOPE_LAYOUT,
        envs.TPU_SPARSE_MLA_ROPE_LAYOUT,
    )
