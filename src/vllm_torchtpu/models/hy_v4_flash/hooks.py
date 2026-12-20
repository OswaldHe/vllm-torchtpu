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
  runs). Under async scheduling with speculative decoding, `VerifyWindows`
  then corrects on the device the lookbacks the host cannot know yet.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import torch

from vllm_torchtpu.compilation.decorators import tpu_compile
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
        self._windows: VerifyWindows | None = None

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
        num_tokens = int(inputs.positions.shape[-1])
        target = backbone.engram_inputs
        if self._staging is None:
            self._staging = np.zeros(target.shape, dtype=np.int32)
        max_tokens = backbone.engram_max_tokens
        engram_sources(runner, num_tokens, max_tokens, self._staging)
        target.copy_(
            torch.from_numpy(self._staging).to(target.device, non_blocking=True)
        )
        windows = self._verify_windows(runner, backbone)
        if windows is not None:
            assert inputs.input_ids is not None, "Hy4-Flash Engram needs the input ids"
            windows.step(runner, target, max_tokens, inputs.input_ids)
        return None

    def precompile(self, runner: Any) -> None:
        backbone = _backbone(runner)
        windows = self._verify_windows(runner, backbone)
        if windows is not None:
            windows.precompile(
                runner,
                backbone.engram_inputs,
                backbone.engram_max_tokens,
                list(runner.num_tokens_paddings),
            )

    def _verify_windows(self, runner: Any, backbone: Any) -> VerifyWindows | None:
        """Speculative decoding under async scheduling only."""
        spec = runner.speculative_config
        if (
            self._windows is None
            and spec is not None
            and runner.scheduler_config.async_scheduling
            and backbone.engram_layers()
        ):
            rows = backbone.engram_inputs.shape[0] - backbone.engram_max_tokens
            self._windows = VerifyWindows(spec.num_speculative_tokens + 1, rows)
        return self._windows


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
    the previous step's tokens are still in flight. Without drafts the
    lookback is settled, ending a step before the chunk's newest in-flight
    token; after a verify window `VerifyWindows` replaces it.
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


class VerifyWindows:
    """The Engram lookbacks of requests that continue a verify window under
    async scheduling, carried on the device.

    When the host stages a step, the previous step's verify windows are in
    flight: how many drafts each accepted, so where its next chunk starts
    and which ids precede it, is known on the device only. This keeps each
    request's ids around its chunk, `orders` before it and its first
    `width` tokens (`[R, orders + width]`), and at the next step replaces
    the host's lookback of each request that had a chunk of at most `width`
    tokens with the ids before its new chunk: the old chunk's first
    `accepted + 1` tokens, `accepted` its scheduled drafts (its tokens but
    one) less the runner's rejected count, which is 0 without drafts.
    After a longer chunk (a prefill) the host's lookback is settled.
    """

    def __init__(self, width: int, num_rows: int) -> None:
        self.width = width
        self._ids: torch.Tensor | None = None
        # Request id -> (row, tokens) of the last step's chunks.
        self._rows: dict[str, tuple[int, int]] = {}
        # Host staging, as `HYV4FlashHooks._staging`.
        self._first = np.zeros(num_rows, dtype=np.int32)
        self._carry = np.zeros((4, num_rows), dtype=np.int32)

    def step(
        self,
        runner: Any,
        inputs: torch.Tensor,
        max_tokens: int,
        input_ids: torch.Tensor,
    ) -> None:
        """Carry the lookbacks into `inputs` (`engram_inputs`, staged), then
        keep this step's chunks."""
        batch = runner.input_batch
        start = runner.chunk_start_index
        lookback = inputs[max_tokens:, :-1]
        rows: dict[str, tuple[int, int]] = {}
        first = self._first
        first[:] = 0
        if start is not None and batch.num_reqs > start:
            if start != 0:
                raise NotImplementedError(
                    "Hy4-Flash Engram carries verify windows within one chunk"
                )
            num_reqs = min(batch.num_reqs, runner.query_start_loc_np.shape[0] - 1)
            starts = runner.query_start_loc_np[: num_reqs + 1].astype(np.int64)
            carry = self._carry
            carry[0] = 0
            pre = runner._pre_async_results
            rejected = None if pre is None else pre.spec_decode_num_rejected_tokens
            for r in range(num_reqs):
                count = int(starts[r + 1] - starts[r])
                req_id = batch.req_ids[r]
                if count == 0 or req_id is None:
                    continue
                first[r] = starts[r]
                if count <= self.width:
                    rows[req_id] = (r, count)
                previous = self._rows.get(req_id)
                if previous is None or rejected is None:
                    continue
                index = pre.req_id_to_index_copy.get(req_id)
                if index is not None:
                    carry[:, r] = (1, previous[0], index, previous[1] - 1)
            if self._ids is not None and rejected is not None and carry[0].any():
                carried = _carry(
                    lookback,
                    self._ids,
                    rejected,
                    torch.from_numpy(carry).to(inputs.device, non_blocking=True),
                )
                lookback.copy_(carried)
        self._rows = rows
        first_device = torch.from_numpy(first).to(inputs.device, non_blocking=True)
        self._ids = _window_ids(lookback, input_ids, first_device, self.width)

    @torch.no_grad()
    def precompile(
        self, runner: Any, inputs: torch.Tensor, max_tokens: int, buckets: list[int]
    ) -> None:
        """Warm `_window_ids` at every token bucket and `_carry`: a compile
        mid-serving allocates HBM scratch next to a full KV cache."""
        from vllm_torchtpu.utils import synchronize_tensors

        lookback = inputs[max_tokens:, :-1]
        device = inputs.device
        first = torch.zeros(lookback.shape[0], dtype=torch.int32, device=device)
        with runner._precompile_timed("Hy4-Flash Engram verify windows"):
            ids = lookback
            for num_tokens in buckets:
                input_ids = torch.zeros(num_tokens, dtype=torch.int32, device=device)
                ids = _window_ids(lookback, input_ids, first, self.width)
                synchronize_tensors([ids])
            rejected = torch.zeros(
                runner._async_spec_source_rows(), dtype=torch.int32, device=device
            )
            carry = torch.zeros(
                (4, lookback.shape[0]), dtype=torch.int32, device=device
            )
            synchronize_tensors([_carry(lookback, ids, rejected, carry)])


@tpu_compile
def _carry(
    lookback: torch.Tensor,
    ids: torch.Tensor,
    rejected: torch.Tensor,
    carry: torch.Tensor,
) -> torch.Tensor:
    """`[R, orders]` lookbacks: for each request `carry[0]` marks, the ids
    before the window after its last one (its row `carry[1]` of `ids`,
    `VerifyWindows`), which accepted `carry[3]` scheduled drafts less
    `rejected[carry[2]]`; the others' `lookback`."""
    orders = lookback.shape[1]
    width = ids.shape[1] - orders
    marked, row, index, drafts = carry.unbind(0)
    accepted = (drafts - rejected[index]).clamp(0, width - 1)
    # The new window starts `accepted + 1` after the old one, which is at
    # column `orders` of `ids`; lookback slot `m` is `m + 1` before it.
    column = accepted[:, None] + orders - torch.arange(orders, device=ids.device)
    carried = ids[row].gather(1, column.long())
    return torch.where(marked[:, None] != 0, carried, lookback)


@tpu_compile
def _window_ids(
    lookback: torch.Tensor, input_ids: torch.Tensor, first: torch.Tensor, width: int
) -> torch.Tensor:
    """`[R, orders + width]`: each request's lookback, oldest first, then
    the `width` ids of its chunk from its first token (`first`)."""
    index = first[:, None] + torch.arange(width, device=first.device)
    window = input_ids.to(torch.int32)[index.clamp(max=input_ids.shape[0] - 1)]
    return torch.cat((lookback.flip(1), window), dim=1)
