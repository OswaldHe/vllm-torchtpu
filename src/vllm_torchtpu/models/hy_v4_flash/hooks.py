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
"""Runner hooks for Hy4-Flash: IndexPool side caches and Engram host inputs.

- `on_kv_cache_config`: allocates each DSA layer's IndexPool caches, addressed
  by the MLA block table, once the block count is known.
- `try_forward`: before every forward, stages where each token's older
  n-gram ids are (`engram_sources`) and copies that to the device buffer the
  compiled forward hashes from. It always returns None (the stock forward
  runs).
"""

from __future__ import annotations

from typing import Any

import numpy as np
import torch

from vllm_torchtpu.logger import init_logger
from vllm_torchtpu.runner.model_adapters import ForwardInputs, ModelHooks

logger = init_logger(__name__)


def indexpool_bytes_per_block(block_size: int, ratio: int) -> int:
    """HBM bytes the IndexPool caches of one DSA layer take per KV block:
    one bf16 pooled key per group plus the f32 tail tile."""
    from vllm_torchtpu.kernels.hy_v4_flash import indexpool

    pool = block_size // ratio * indexpool.DIM * 2
    return pool + indexpool.TAIL_ROWS * indexpool.DIM * 4


def register_cache_key() -> None:
    """Hash the parameter banks' source into the compile cache key.

    `on_load` moves the small per-layer tensors into stacks after loading, so
    a compiled forward reads its inputs from the layout `param_bank` builds;
    one compiled for another layout fails on its first call.
    """
    from vllm_torchtpu.compilation.tpu_compiler import register_compile_cache_key

    register_compile_cache_key(
        "hy_v4_flash",
        paths=("vllm_torchtpu/models/hy_v4_flash/param_bank.py",),
    )


def _backbone(runner: Any):
    from vllm_torchtpu.models.hy_v4_flash.model import HYV4FlashModel

    for module in runner.model.modules():
        if isinstance(module, HYV4FlashModel):
            return module
    raise RuntimeError("Hy4-Flash hooks found no HYV4FlashModel")


class HYV4FlashHooks(ModelHooks):
    def __init__(self) -> None:
        # Host copy of the backbone's `engram_inputs`.
        self._staging: np.ndarray | None = None

    def on_load(self, runner: Any) -> None:
        # 648 fewer forward inputs, each costing the host time at every launch
        # (`param_bank`). Last, once loading has placed every tensor.
        from vllm_torchtpu.models.hy_v4_flash.param_bank import bank_small_tensors

        bank_small_tensors(runner.model)

    def on_kv_cache_config(self, runner: Any, kv_cache_config: Any) -> None:
        backbone = _backbone(runner)
        block_size = kv_cache_config.kv_cache_groups[0].kv_cache_spec.block_size
        num_blocks = kv_cache_config.num_blocks
        indexers = backbone.indexers()
        for indexer in indexers:
            indexer.allocate_caches(num_blocks, block_size, runner.device)
        if indexers:
            per_layer = indexpool_bytes_per_block(block_size, indexers[0].ratio)
            per_layer *= num_blocks
            logger.info(
                "Hy4-Flash IndexPool caches: %d layers x %.1f MiB (%d blocks of %d)",
                len(indexers),
                per_layer / 2**20,
                num_blocks,
                block_size,
            )

    def kv_cache_budget(self, runner: Any, available: int) -> int:
        """Leave room for the IndexPool caches, which hold per-block state
        outside the MLA KV cache spec (see `on_kv_cache_config`)."""
        from vllm_torchtpu.layers.adapter.attention import PallasMLAttentionBackend

        backbone = _backbone(runner)
        indexers = backbone.indexers()
        if not indexers:
            return available
        config = backbone.config
        block_size = runner.cache_config.block_size
        mla_block = PallasMLAttentionBackend.get_sparse_kv_cache_page_size_bytes(
            block_size,
            config.kv_lora_rank + config.qk_rope_head_dim,
            runner.cache_config.cache_dtype,
        ) * len(backbone.layers)
        index_block = len(indexers) * indexpool_bytes_per_block(
            block_size, indexers[0].ratio
        )
        budget = available - index_block
        budget = budget * mla_block // (mla_block + index_block)
        logger.info(
            "Hy4-Flash: KV budget %.2f GiB of %.2f GiB; the rest holds the "
            "IndexPool caches.",
            budget / 2**30,
            available / 2**30,
        )
        return max(budget, 0)

    def try_forward(self, runner: Any, inputs: ForwardInputs) -> tuple | None:
        backbone = _backbone(runner)
        if not backbone.engram_layers():
            return None
        if runner.speculative_config is not None and (
            runner.scheduler_config.async_scheduling
        ):
            raise NotImplementedError(
                "Hy4-Flash Engram reads the ids before each chunk from the "
                "host: speculative decoding needs async scheduling off"
            )
        num_tokens = int(inputs.positions.shape[-1])
        target = backbone.engram_inputs
        if self._staging is None:
            self._staging = np.zeros(target.shape, dtype=np.int32)
        max_tokens = backbone.engram_max_tokens
        engram_sources(runner, num_tokens, max_tokens, self._staging)
        target.copy_(
            torch.from_numpy(self._staging).to(target.device, non_blocking=True)
        )
        return None


def engram_sources(
    runner: Any, num_tokens: int, max_tokens: int, staging: np.ndarray
) -> None:
    """Stage the chunk that `_prepare_inputs` just built for
    `HYV4FlashModel._engram_inputs`, in `staging` (`[max_tokens + R,
    orders + 1]` int32).

    Token `t`'s row holds, for its positions `p-1, p-2, ...`, the index of
    that id in `input_ids` (an earlier token of its request's chunk) or
    else in its request's lookback (`num_tokens + r * orders + m`), `-1` for
    none; then 1 for real tokens. Request `r`'s row (`max_tokens + r`) holds
    its ids before its chunk, `-1` before the sequence start.

    The device reads every id of the chunk itself: under async scheduling
    the previous step's tokens are still in flight. The lookback is settled:
    it ends a step before the chunk's newest in-flight token.
    """
    orders = staging.shape[1] - 1
    staging[:num_tokens] = -1
    staging[:num_tokens, orders] = 0
    staging[max_tokens:, :orders] = -1
    batch = runner.input_batch
    start = runner.chunk_start_index
    if start is None or batch.num_reqs == 0:
        return
    max_reqs = min(batch.num_reqs - start, runner.query_start_loc_np.shape[0] - 1)
    if max_reqs <= 0:
        return
    assert max_reqs <= staging.shape[0] - max_tokens, "more requests than rows"
    starts = runner.query_start_loc_np[: max_reqs + 1].astype(np.int64)
    total = int(starts[-1])
    if total == 0 or total > num_tokens:
        return
    counts = np.diff(starts)
    request = np.repeat(np.arange(max_reqs), counts)
    token = np.arange(total)
    offset = token - starts[request]
    for k in range(1, orders + 1):
        lookback = num_tokens + request * orders + (k - offset - 1)
        staging[:total, k - 1] = np.where(offset >= k, token - k, lookback)
    staging[:total, orders] = 1
    # Each scheduled request's ids before its chunk.
    scheduled = np.flatnonzero(counts)
    first = runner.positions_np[starts[scheduled]].astype(np.int64)
    rows = start + scheduled
    for m in range(orders):
        source = first - 1 - m
        ids = batch.token_ids_cpu[rows, np.maximum(source, 0)]
        staging[max_tokens + scheduled, m] = np.where(source >= 0, ids, -1)
