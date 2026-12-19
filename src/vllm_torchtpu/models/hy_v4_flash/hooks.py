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
- `try_forward`: before every forward, hashes the chunk's n-grams on the host,
  gathers the local Engram rows and copies them to the device buffers that the
  compiled forward reads. It always returns None (the stock forward runs).
  Under async scheduling a decode token was sampled by the previous step,
  still in flight, so the hook first waits for that step's sampled tokens.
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
        self._staging: torch.Tensor | None = None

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
        engrams = backbone.engram_layers()
        if not engrams:
            return None
        num_tokens = int(inputs.positions.shape[-1])
        if self._staging is None:
            self._staging = torch.zeros(
                backbone.engram_inputs.shape, dtype=torch.bfloat16
            )
        staging = self._staging[:num_tokens]
        # The ids `_history` reads must include the tokens the previous async
        # step sampled; the runner settles them only after this forward.
        runner.write_prev_async_token_ids()
        history, live = self._history(runner, num_tokens)
        if history is None:
            staging[:, -1] = 0
        else:
            buckets = backbone.hasher.buckets(history)
            # Upstream updates a token only if it has a bucket (not pad, not
            # padding); every layer skips the same tokens.
            live &= (buckets[0] >= 0).any(-1)
            for layer in backbone.engram_decoder_layers():
                start, end = layer.engram_columns
                engram = layer.engram_layer
                assert engram is not None and layer.engram_index is not None
                engram.table.gather(buckets[layer.engram_index], staging[:, start:end])
            staging[:, -1] = torch.from_numpy(live).to(torch.bfloat16)
        target = backbone.engram_inputs[:num_tokens]
        target.copy_(staging.to(target.device, non_blocking=True))
        return None

    @staticmethod
    def _history(runner: Any, num_tokens: int) -> tuple[np.ndarray | None, np.ndarray]:
        """`[num_tokens, 3]` ids at `p, p-1, p-2` (`-1` before the sequence
        start, and for padding) and the per-token liveness, from the host
        inputs of the chunk that `_prepare_inputs` just built."""
        live = np.zeros(num_tokens, dtype=bool)
        batch = runner.input_batch
        start = getattr(runner, "chunk_start_index", None)
        if start is None or batch.num_reqs == 0:
            return None, live
        max_reqs = min(batch.num_reqs - start, runner.query_start_loc_np.shape[0] - 1)
        if max_reqs <= 0:
            return None, live
        starts = runner.query_start_loc_np[: max_reqs + 1].astype(np.int64)
        total = int(starts[-1])
        if total == 0 or total > num_tokens:
            return None, live
        counts = np.diff(starts)
        rows = start + np.repeat(np.arange(max_reqs), counts)
        positions = runner.positions_np[:total].astype(np.int64)
        token_ids = batch.token_ids_cpu
        history = np.full((num_tokens, 3), -1, dtype=np.int64)
        for shift in range(3):
            source = positions - shift
            valid = source >= 0
            ids = token_ids[rows, np.maximum(source, 0)]
            history[:total, shift] = np.where(valid, ids, -1)
        live[:total] = True
        # A padded row hashes as missing history and is masked by `live`.
        own = history[:, 0]
        return history, live & (own >= 0)
