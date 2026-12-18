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
"""

from __future__ import annotations

from typing import Any

import numpy as np
import torch

from vllm_torchtpu.logger import init_logger
from vllm_torchtpu.runner.model_adapters import ForwardInputs, ModelHooks

logger = init_logger(__name__)


def _backbone(runner: Any):
    from vllm_torchtpu.models.hy_v4_flash.model import HYV4FlashModel

    for module in runner.model.modules():
        if isinstance(module, HYV4FlashModel):
            return module
    raise RuntimeError("Hy4-Flash hooks found no HYV4FlashModel")


class HYV4FlashHooks(ModelHooks):
    def __init__(self) -> None:
        self._staging: dict[int, torch.Tensor] = {}

    def on_kv_cache_config(self, runner: Any, kv_cache_config: Any) -> None:
        backbone = _backbone(runner)
        block_size = kv_cache_config.kv_cache_groups[0].kv_cache_spec.block_size
        num_blocks = kv_cache_config.num_blocks
        indexers = backbone.indexers()
        for indexer in indexers:
            indexer.allocate_caches(num_blocks, block_size, runner.device)
        if indexers:
            per_layer = (
                indexers[0].raw_cache.numel() + indexers[0].pool_cache.numel()
            ) * 2
            logger.info(
                "Hy4-Flash IndexPool caches: %d layers x %.1f MiB (%d blocks of %d)",
                len(indexers),
                per_layer / 2**20,
                num_blocks,
                block_size,
            )

    def try_forward(self, runner: Any, inputs: ForwardInputs) -> tuple | None:
        backbone = _backbone(runner)
        engrams = backbone.engram_layers()
        if not engrams:
            return None
        num_tokens = int(inputs.positions.shape[-1])
        history, live = self._history(runner, num_tokens)
        if history is None:
            for engram in engrams:
                engram.live[:num_tokens].zero_()
            return None
        buckets = backbone.hasher.buckets(history)
        # Upstream updates a token only if it has a bucket (not pad, not
        # padding); every layer skips the same tokens.
        live &= (buckets[0] >= 0).any(-1)
        live_host = torch.from_numpy(live.astype(np.float32)).to(torch.bfloat16)
        live_host = live_host.view(num_tokens, 1, 1)
        for index, engram in enumerate(engrams):
            staging = self._staging_buffer(engram, num_tokens)
            engram.table.gather(buckets[index], staging)
            engram.rows[:num_tokens].copy_(staging.to(engram.rows.device))
            engram.live[:num_tokens].copy_(live_host.to(engram.live.device))
        return None

    def _staging_buffer(self, engram: Any, num_tokens: int) -> torch.Tensor:
        key = id(engram)
        buffer = self._staging.get(key)
        if buffer is None or buffer.shape[0] < num_tokens:
            buffer = torch.empty(
                (engram.rows.shape[0], engram.local_width), dtype=torch.bfloat16
            )
            self._staging[key] = buffer
        return buffer[:num_tokens]

    @staticmethod
    def _history(
        runner: Any, num_tokens: int
    ) -> tuple[np.ndarray | None, np.ndarray]:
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
