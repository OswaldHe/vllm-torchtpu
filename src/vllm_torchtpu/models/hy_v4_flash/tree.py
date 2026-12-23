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
"""Hy4-Flash DFly: verify a second draft path in a one-request step's spare
rows (TPU_HY4_DFLY_TREE).

At one request, a verify window of `q` tokens fills `q` rows of a token
bucket of at least `2 q`. The drafter also drafts a second path for the
request (`dfly_memory.tree_branch`): its chain up to the depth where its
runner-up is likeliest to take over, then the runner-up's continuation. The
step verifies that path in rows `q` to `2 q` as a second request of the same
program, and keeps whichever path the target accepts further.

Both paths write their KV at the same positions, so the second gets its own
copy of the request's current page: page 0, the KV block pool's null block,
which the block manager never gives to a request. `copy_pages` copies the
page there in every layer's MLA cache and IndexPool cache, and the second
request's block table maps the page to it. After the forward the target's
greedy tokens (from the drafter's int8 head) score both paths. When the
second accepts more, its rows replace the first's: the hidden states, the
input ids (so the drafts the sampler verifies, the token memory and the
Engram carry follow), the IndexPool selections, and the page, copied back.
Greedy requests only: the choice reads the target's greedy tokens.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Callable
from typing import Any

import jax
import numpy as np
import torch
from torch.tpu import pallas
from vllm.forward_context import get_forward_context

from vllm_torchtpu.compilation.decorators import tpu_compile
from vllm_torchtpu.kernels.hy_v4_flash.engram_hash import EngramStaging
from vllm_torchtpu.kernels.page_copy import copy_pages
from vllm_torchtpu.logger import init_logger
from vllm_torchtpu.runner.tpu_runner_async_output import (
    compiled_extract_draft_token_ids,
)

logger = init_logger(__name__)

# The KV block pool's null block: no request holds it.
SCRATCH_PAGE = 0


def _copy_op(pools: int):
    """`copy_pages` on `pools` caches, each donated and updated in place."""

    def run(src: jax.Array, dst: jax.Array, *caches: jax.Array):
        return copy_pages(src, dst, *caches)

    op = pallas.jax_op(
        f"pallas::copy_pages_p{pools}",
        run,
        donate_argnums=tuple(range(2, 2 + pools)),
    )
    op.register_fake(
        lambda src, dst, *caches: tuple(torch.empty_like(c) for c in caches)
    )
    return op


def stage_second_request(
    staging: np.ndarray, layout: EngramStaging, num_tokens: int, q: int
) -> None:
    """Stage the Engram inputs of rows `[q, 2 q)` as a second request that
    repeats the first's (`engram_sources`, `VerifyWindows.stage`): its
    tokens' sources shifted to its rows and lookback, the first's lookback
    and carry fields."""
    orders, reqs = layout.orders, layout.max_reqs
    tokens = staging[: layout.lookback].reshape(orders + 1, layout.max_tokens)
    first = tokens[:orders, :q]
    tokens[:orders, q : 2 * q] = np.where(first < num_tokens, first + q, first + orders)
    tokens[orders, q : 2 * q] = 1
    lookbacks = staging[layout.lookback : layout.requests].reshape(reqs, orders)
    lookbacks[1] = lookbacks[0]
    requests = staging[layout.requests : layout.num_reqs].reshape(2, reqs)
    requests[:, 1] = q
    staging[layout.num_reqs] = 2
    fields = staging[layout.carry :].reshape(-1, reqs)
    fields[:, 1] = fields[:, 0]


def add_second_request(
    input_ids: torch.Tensor,
    positions: torch.Tensor,
    qsl: torch.Tensor,
    seq_lens: torch.Tensor,
    tables: torch.Tensor,
    distribution: torch.Tensor,
    path: torch.Tensor,
    mask: torch.Tensor | None,
    *,
    q: int,
    width: int,
    block_size: int,
) -> tuple[torch.Tensor, ...]:
    """Rows `[q, 2 q)` as a second request: the first's bonus, then `path`
    `[1, >= q - 1]`, at the first's positions, unpadded in `mask` (all in
    place). Returns the step's attention metadata with that request,
    `(query_start_loc, seq_lens, block_tables, request_distribution)`,
    and `[1]` the first's page that holds the window, which the second's
    block table maps to `SCRATCH_PAGE`."""
    ids = torch.cat([input_ids[:1], path[0, : q - 1].to(input_ids.dtype)])
    input_ids[q : 2 * q].copy_(ids)
    positions[q : 2 * q].copy_(positions[:q])
    if mask is not None:
        mask[q : 2 * q].fill_(False)
    index = torch.arange(qsl.shape[0], device=qsl.device)
    qsl = torch.where(index >= 2, 2 * q, qsl)
    index = torch.arange(seq_lens.shape[0], device=seq_lens.device)
    seq_lens = torch.where(index == 1, seq_lens[0], seq_lens)
    page = (positions[:1] // block_size).to(torch.int64)
    row = tables[:width]
    main = row.gather(0, page)
    columns = torch.arange(width, device=tables.device)
    shadow = torch.where(columns == page, SCRATCH_PAGE, row)
    tables = torch.cat([row, shadow, tables[2 * width :]])
    # Both windows are static verify windows (`[decode, verify, mixed]` ends).
    step = torch.tensor([0, 1, 1], dtype=distribution.dtype, device=qsl.device)
    return qsl, seq_lens, tables, distribution + step, main.to(torch.int32)


def keep_the_winner(
    hidden: torch.Tensor,
    input_ids: torch.Tensor,
    mask: torch.Tensor | None,
    main: torch.Tensor,
    snapshots: list[torch.Tensor],
    greedy: torch.Tensor,
    *,
    q: int,
    skipped: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Score both windows' drafts against the target's `greedy` tokens `[2
    q]`; where the second accepts more, its rows replace the first's in
    `input_ids` and `snapshots` (in place) and in the returned hidden
    states, and the returned `[1]` destination of the page copy back is
    `main`, else `SCRATCH_PAGE` (nothing to copy). Rows `[q, 2 q)` go back
    to padding in `mask`."""
    greedy = greedy.view(2, q)
    drafted = input_ids[: 2 * q].view(2, q)[:, 1:].to(greedy.dtype)
    right = (drafted == greedy[:, :-1]) & (drafted != skipped)
    accepted = torch.cumprod(right.to(torch.int32), dim=1).sum(dim=1)
    win = accepted[1] > accepted[0]
    hidden = torch.cat([torch.where(win, hidden[q : 2 * q], hidden[:q]), hidden[q:]])
    input_ids[:q].copy_(torch.where(win, input_ids[q : 2 * q], input_ids[:q]))
    for snapshot in snapshots:
        snapshot[:q].copy_(torch.where(win, snapshot[q : 2 * q], snapshot[:q]))
    if mask is not None:
        mask[q : 2 * q].fill_(True)
    return hidden, torch.where(win, main, SCRATCH_PAGE)


def _signature(*tensors: torch.Tensor) -> tuple:
    return tuple((tuple(t.shape), t.dtype) for t in tensors)


class TreeStep:
    """Runs the steps whose one request's second path fits (`path`)."""

    def __init__(self, runner: Any, proposer: Any, backbone: Any) -> None:
        self.q = proposer.speculative_config.num_speculative_tokens + 1
        self.block_size = runner.cache_config.block_size
        self.width = runner.max_num_blocks_per_req
        self._proposer = proposer
        self._skipped = proposer.mask_token_id
        draft = proposer.draft_model
        q, width, block_size = self.q, self.width, self.block_size
        skipped = self._skipped
        layers = runner.vllm_config.compilation_config.static_forward_context
        pools: list[torch.Tensor] = []
        for layer in backbone.layers:
            attn = layer.self_attn
            pools.extend(layers[attn.mla_attn.layer_name].kv_cache)
            indexer = attn.compressed_indexer
            if indexer is not None:
                pools.extend([indexer.tail_cache, indexer.pool_cache])
        assert all(p.shape[0] == pools[0].shape[0] for p in pools), "pages"
        self._pools = pools
        self._scratch = torch.tensor(
            [SCRATCH_PAGE], dtype=torch.int32, device=runner.device
        )
        op = _copy_op(len(pools))

        def copy(src: torch.Tensor, dst: torch.Tensor, caches: list[torch.Tensor]):
            for cache, new in zip(caches, op(src, dst, *caches)):
                cache.copy_(new)

        def prepare(
            input_ids, positions, qsl, seq_lens, tables, distribution, path, mask
        ):
            return add_second_request(
                input_ids,
                positions,
                qsl,
                seq_lens,
                tables,
                distribution,
                path,
                mask,
                q=q,
                width=width,
                block_size=block_size,
            )

        def finish(hidden, input_ids, mask, main, snapshots: list[torch.Tensor]):
            greedy = draft.top_tokens(hidden[: 2 * q])
            return keep_the_winner(
                hidden, input_ids, mask, main, snapshots, greedy, q=q, skipped=skipped
            )

        # The input shapes `precompile` compiled for, checked at the first step.
        self._signature: tuple | None = None
        self._checked = False
        self._copy = tpu_compile(copy)
        self._prepare = tpu_compile(prepare)
        self._finish = tpu_compile(finish)

    @torch.no_grad()
    def precompile(self, runner: Any) -> None:
        """Compile the step's programs before serving (a compile mid-serving
        allocates HBM scratch next to a full KV cache): `prepare` on zeros
        shaped like a step's, the copy with nothing to copy, and `finish`,
        whose two paths then tie, so it changes nothing it writes."""
        q, device = self.q, runner.device
        tokens = min(p for p in runner.num_tokens_paddings if p >= 2 * q)
        reqs = runner.num_reqs_max_model_len
        int32 = torch.int32
        input_ids = torch.zeros(tokens, dtype=runner.input_ids_cpu.dtype, device=device)
        positions = torch.zeros(tokens, dtype=runner.positions_cpu.dtype, device=device)
        state = getattr(runner, "_token_padding_state", None)
        mask = None if state is None else state.local_padding_mask
        *_, main = self._prepare(
            input_ids,
            positions,
            torch.zeros(reqs + 1, dtype=int32, device=device),
            torch.zeros(reqs, dtype=int32, device=device),
            torch.zeros(reqs * self.width, dtype=int32, device=device),
            torch.zeros(3, dtype=int32, device=device),
            torch.zeros((1, q - 1), dtype=torch.int64, device=device),
            mask,
        )
        self._copy(self._scratch, self._scratch, self._pools)
        hidden = torch.zeros(
            (tokens, runner.model_config.get_hidden_size()),
            dtype=runner.model_config.dtype,
            device=device,
        )
        self._finish(hidden, input_ids, mask, main, list(self._proposer._snapshots))
        self._signature = _signature(input_ids, positions, hidden)
        logger.info("Hy4-Flash DFly tree steps compiled for %d-token buckets", tokens)

    def path(self, runner: Any, num_tokens: int) -> Any:
        """The request's second path (`DFlyProposer.tree_path`) when this
        step is one greedy request's verify window of `q` tokens in a bucket
        of at least `2 q`, under async scheduling, whose window stays in one
        KV page; else None."""
        batch = runner.input_batch
        spec = getattr(runner, "_step_spec_decode_metadata", None)
        q = self.q
        if (
            spec is None
            or not runner.scheduler_config.async_scheduling
            or runner.chunk_start_index != 0
            or batch.num_reqs != 1
            or num_tokens < 2 * q
            or int(runner.query_start_loc_np[1]) != q
            or list(spec.draft_lengths_cpu) != [q - 1]
            or runner._request_distribution_cpu.tolist() != [0, 1, 1]
            or not batch.all_greedy
        ):
            return None
        # The host's position assumes every draft of the last step accepted.
        last = int(runner.positions_np[0]) + q - 1
        if (last - 2 * q + 2) // self.block_size != last // self.block_size:
            return None
        return self._proposer.tree_path(batch.req_ids[0])

    def run(
        self,
        runner: Any,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        path: tuple[torch.Tensor, torch.Tensor],
        forward: Callable[[], tuple[torch.Tensor, Any]],
        redo: Callable[[torch.Tensor], None] | None,
    ) -> tuple[torch.Tensor, Any]:
        """The step's forward with the second path in rows `[q, 2 q)`, as
        `(hidden_states, aux_hidden_states)` with the winner's in rows
        `[0, q)`. `forward` runs the model; `redo` records the Engram carry
        again from the winner's ids."""
        context = get_forward_context()
        saved = context.attn_metadata
        assert isinstance(saved, dict), "per-layer attention metadata"
        md = next(iter(saved.values()))
        assert md.block_tables.numel() == md.seq_lens.numel() * self.width
        if not self._checked:
            self._checked = True
            hidden = torch.empty(
                (input_ids.shape[0], runner.model_config.get_hidden_size()),
                dtype=runner.model_config.dtype,
            )
            if self._signature != _signature(input_ids, positions, hidden):
                logger.warning(
                    "Hy4-Flash DFly tree step inputs differ from the precompiled "
                    "ones (%s, not %s): the step compiles now",
                    _signature(input_ids, positions, hidden),
                    self._signature,
                )
        state = getattr(runner, "_token_padding_state", None)
        mask = None if state is None else state.local_padding_mask
        qsl, seq_lens, tables, distribution, main = self._prepare(
            input_ids,
            positions,
            md.query_start_loc,
            md.seq_lens,
            md.block_tables,
            md.request_distribution,
            path[1],
            mask,
        )
        self._copy(main, self._scratch, self._pools)
        replaced: dict[int, Any] = {}
        for value in saved.values():
            if id(value) not in replaced:
                replaced[id(value)] = dataclasses.replace(
                    value,
                    query_start_loc=qsl,
                    seq_lens=seq_lens,
                    block_tables=tables,
                    request_distribution=distribution,
                )
        context.attn_metadata = {k: replaced[id(v)] for k, v in saved.items()}
        try:
            hidden, aux = forward()
        finally:
            context.attn_metadata = saved
        hidden, back = self._finish(
            hidden, input_ids, mask, main, list(self._proposer._snapshots)
        )
        self._copy(self._scratch, back, self._pools)
        spec = runner._step_spec_decode_metadata
        spec.draft_token_ids = compiled_extract_draft_token_ids(
            input_ids,
            spec.final_logits_indices,
            spec.target_logits_indices,
            runner._skipped_draft_token_id,
        )
        if redo is not None:
            redo(input_ids)
        return hidden, aux
