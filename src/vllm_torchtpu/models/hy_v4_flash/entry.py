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
"""Import-clean vLLM config hook for Tencent Hy4-Flash on TPU.

`register()` imports it in every process, so it imports no framework at load
time; the HF config classes that need transformers are in `config.py`.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from vllm.model_executor.models.config import VerifyAndUpdateConfig

from vllm_torchtpu import env_override
from vllm_torchtpu.logger import init_logger
from vllm_torchtpu.worker import cpu_pinning

if TYPE_CHECKING:
    from vllm.config import VllmConfig

logger = init_logger(__name__)

# XLA waits for a SparseCore call right after starting it unless its
# latency-hiding scheduler runs again once the SparseCore calls are placed.
SPARSE_CORE_OVERLAP_FLAG = (
    "--xla_tpu_rerun_latency_hiding_scheduler_post_sc_assignment=true"
)


def sparse_core_gather() -> bool:
    """Whether prefill chunks copy their Engram tiles on the SparseCores
    (`models/hy_v4_flash/engram.py`): only when the served `LIBTPU_INIT_ARGS`
    let the copies overlap the TensorCore (`SPARSE_CORE_OVERLAP_FLAG`).
    Without the overlap they take as long as the TensorCore's copies, and the
    program also loads the SparseCore's code."""
    return SPARSE_CORE_OVERLAP_FLAG in env_override.experimental_libtpu_init_args()


def sparse_core_select_share() -> int:
    """Sixteenths of a prefill's IndexPool selection blocks that the
    SparseCores select (`kernels/hy_v4_flash/indexpool.py`):
    `TPU_HY4_INDEXPOOL_SC_SHARE` when the served `LIBTPU_INIT_ARGS` let them
    overlap the TensorCore (`SPARSE_CORE_OVERLAP_FLAG`), else none."""
    from vllm_torchtpu import envs

    return envs.TPU_HY4_INDEXPOOL_SC_SHARE if sparse_core_gather() else 0


def sparse_core_compact_runs() -> int:
    """Runs in which the SparseCores copy DSA verify windows' selected
    groups into compact pages for their attention (`kernels/hy_v4_flash/
    dsa_compact_sc.py`), 0 for none: `TPU_HY4_DSA_SC_COMPACT`, but one
    unless the served `LIBTPU_INIT_ARGS` let a second run's copies overlap
    the first's attention (`SPARSE_CORE_OVERLAP_FLAG`)."""
    from vllm_torchtpu import envs

    return min(int(envs.TPU_HY4_DSA_SC_COMPACT), 2 if sparse_core_gather() else 1)


class TPUHYV4FlashConfig(VerifyAndUpdateConfig):
    """Rejects or adjusts the engine options the TPU Hy4-Flash port needs.

    - The compressed indexer and Engram keep no per-block state that prefix
      caching could share, so prefix caching is turned off.
    - Only tensor parallelism (with or without expert parallelism) on one
      host is supported.
    - The only speculative decoding is the checkpoint's DFly drafter.
    - The Hy4-Flash kernels need the TensorCore sparse-MLA cache layout.
    """

    @staticmethod
    def verify_and_update_config(vllm_config: VllmConfig) -> None:
        cache = vllm_config.cache_config
        if cache.enable_prefix_caching:
            logger.warning("Hy4-Flash: turning prefix caching off.")
            cache.enable_prefix_caching = False
        parallel = vllm_config.parallel_config
        if parallel.pipeline_parallel_size != 1:
            raise ValueError("Hy4-Flash on TPU does not support pipeline parallelism")
        if parallel.data_parallel_size != 1:
            raise ValueError("Hy4-Flash on TPU does not support data parallelism")
        if parallel.prefill_context_parallel_size != 1:
            raise ValueError(
                "Hy4-Flash on TPU requires prefill_context_parallel_size=1"
            )
        if parallel.decode_context_parallel_size != 1:
            raise ValueError("Hy4-Flash on TPU requires decode_context_parallel_size=1")
        _check_speculative_decoding(vllm_config)
        text = vllm_config.model_config.hf_text_config
        tp = parallel.tensor_parallel_size
        for name in ("num_attention_heads", "swa_num_attention_heads"):
            if getattr(text, name) % tp:
                raise ValueError(f"{name} must be divisible by tensor_parallel_size")
        heads = (text.engram_max_ngram_size - 1) * text.engram_n_head_per_ngram
        if text.engram_layer_ids and tp > heads:
            raise ValueError("Engram needs at least one hash head per TP rank")
        _check_cache_layout()
        _warn_on_slower_moe_settings()
        _warn_on_slower_engram_settings()
        # Each worker's threads run on its chip's NUMA node after warmup. A
        # default only: `tpu_cpu_pinning: false` still turns it off.
        vllm_config.additional_config.setdefault(cpu_pinning.KEY, True)


def _check_speculative_decoding(vllm_config: VllmConfig) -> None:
    # Here, not at module load: `register()` imports this module.
    from vllm_torchtpu.models.hy_v4_flash.dfly_config import METHOD

    spec = vllm_config.speculative_config
    if spec is None:
        return
    if spec.custom_method != METHOD:
        raise ValueError(
            "Hy4-Flash on TPU speculates only with its DFly drafter: "
            """--speculative-config '{"method": "dfly"}'"""
        )


def _check_cache_layout() -> None:
    """The Hy4-Flash attention kernels (`kernels/hy_v4_flash/mla.py`,
    `kernels/mla/tensorcore_kv_write.py`) read and write the sparse-MLA
    caches in the TensorCore layout only."""
    from vllm_torchtpu import envs

    layouts = (envs.TPU_SPARSE_MLA_NOPE_LAYOUT, envs.TPU_SPARSE_MLA_ROPE_LAYOUT)
    if layouts != ("tensorcore", "tensorcore"):
        raise ValueError(
            "Hy4-Flash on TPU needs the TensorCore sparse-MLA cache layout: set "
            "TPU_SPARSE_MLA_NOPE_LAYOUT=tensorcore and "
            f"TPU_SPARSE_MLA_ROPE_LAYOUT=tensorcore (got {layouts})."
        )


def _warn_on_slower_engram_settings() -> None:
    """Name the scheduler flag that lets the SparseCores read a prefill
    chunk's Engram rows while the TensorCore computes."""
    if not sparse_core_gather():
        logger.warning_once(
            "Hy4-Flash: without %s in LIBTPU_INIT_ARGS, prefill chunks read "
            "their Engram rows on the TensorCore instead of overlapping the "
            "reads on the SparseCores.",
            SPARSE_CORE_OVERLAP_FLAG,
        )


def _warn_on_slower_moe_settings() -> None:
    """Name the MoE settings that the routed experts are faster with.

    Without them the experts still compute the same result: the padding rows
    of a step route to real experts, whose FP8 weights the routed-expert
    kernel then reads, and a step of more than 2,048 tokens (`gmm_v2`) moves
    its routed rows with SparseCore gathers.
    """
    from vllm_torchtpu import envs

    missing = []
    if not envs.TPU_MOE_SKIP_PADDED_TOKENS:
        missing.append("TPU_MOE_SKIP_PADDED_TOKENS=1 (skips the padding rows' routes)")
    if envs.USE_MOE_SPARSE_CORE:
        missing.append(
            "USE_MOE_SPARSE_CORE=0 (moves the routed rows on the TensorCore, "
            "faster on v6e)"
        )
    if missing:
        logger.warning_once(
            "Hy4-Flash: the routed experts run slower without %s.",
            " and ".join(missing),
        )
