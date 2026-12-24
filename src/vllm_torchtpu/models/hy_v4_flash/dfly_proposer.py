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
"""The proposer of Hy4-Flash's DFly drafter (`dfly.py`).

Each step, after the target's forward, every request drafts one block: its
bonus token at the position after its last accepted token (the anchor), then
`K` mask tokens. The block reads three things the target left on device:

- the target's final hidden state at the row that sampled the bonus (the
  verify window's last accepted query, or the prompt chunk's last query);
- for each draft layer, the groups the target's IndexPool selected for that
  same row at the draft layer's index layer (`HyFlashAttention`'s
  `selection_snapshot`), plus the block's own groups;
- the target's MLA cache at the draft layer's KV layer, into which the draft
  writes its block's latent KV. The target's next verify window rewrites all
  of those positions before reading them.

A request whose block would end past `max_model_len` drafts against the null
block instead, so its writes cannot reach its real pages.

It reuses `DFlashProposer`'s buckets, block layout and attention metadata;
the draft forward replaces DFlash's context-KV pass and forward.
"""

from __future__ import annotations

import dataclasses
from typing import TYPE_CHECKING, Any, cast

import numpy as np
import torch
import torch.nn.functional as F
from vllm.distributed import get_tensor_model_parallel_rank
from vllm.forward_context import set_forward_context

from vllm_torchtpu import envs
from vllm_torchtpu.compilation import shape_variants
from vllm_torchtpu.compilation.decorators import tpu_compile
from vllm_torchtpu.kernels.hy_v4_flash.indexpool import mask_words
from vllm_torchtpu.kernels.hy_v4_flash.token_memory_sc import CHUNK
from vllm_torchtpu.kernels.sparse_core.support import get_sparse_core_info
from vllm_torchtpu.layers.adapter import token_padding
from vllm_torchtpu.models.hy_v4_flash import dfly_memory, tree
from vllm_torchtpu.models.hy_v4_flash.dfly import HYV4FlashDFlyForCausalLM
from vllm_torchtpu.models.hy_v4_flash.dfly_config import DFlySettings
from vllm_torchtpu.models.vllm.vllm_model_wrapper_context import (
    set_vllm_model_wrapper_context,
)
from vllm_torchtpu.runner.tpu_runner_async_output import INVALID_TOKEN_ID
from vllm_torchtpu.spec_decode.dflash import DFlashProposer
from vllm_torchtpu.spec_decode.utils import DraftChunkInputs, fit_rows
from vllm_torchtpu.utils import synchronize_tensors

# The token memory's suffixes: the longest of 2 to 8 tokens that recurs.
MEMORY_MIN_N, MEMORY_MAX_N = 2, 8

if TYPE_CHECKING:
    from vllm.config import VllmConfig

    from vllm_torchtpu.layers.core.attention_metadata import AttentionMetadata
    from vllm_torchtpu.runner.tpu_runner import TPUModelRunner


def with_block_groups(
    words: torch.Tensor, anchor: torch.Tensor, block_size: int, group_size: int
) -> torch.Tensor:
    """`[R, 1, W]` int32 selections `words` (bit `b` of word `w` is group
    `32 * w + b`) with the groups of positions `anchor .. anchor + block_size
    - 1` (`[R]`) added."""
    rows, _, width = words.shape
    first = anchor // group_size
    last = (anchor + block_size - 1) // group_size
    bits = torch.zeros((rows, width), dtype=torch.int32, device=words.device)
    one = torch.ones_like(first)
    # The groups a block can span: distinct bits, so adding them ORs them.
    for k in range(-(-(block_size - 1) // group_size) + 1):
        group = first + k
        bit = torch.where(group <= last, one << (group % 32), 0)
        index = torch.clamp(group // 32, max=width - 1)
        bits.scatter_add_(1, index.unsqueeze(1), bit.unsqueeze(1).to(torch.int32))
    return words | bits.unsqueeze(1)


def append_training_rows(
    path: str,
    req_ids: list[str],
    anchors: torch.Tensor,
    bonus: torch.Tensor,
    drafts: torch.Tensor,
    states: torch.Tensor,
) -> None:
    """Appends one row per request: `states` (bf16 `[rows, slots, hidden]`)
    to PATH.bin, "request anchor bonus draft,draft,..." to PATH.idx."""
    with open(path + ".bin", "ab") as f:
        f.write(states.contiguous().view(torch.int16).numpy().tobytes())
    with open(path + ".idx", "a") as f:
        for i, req_id in enumerate(req_ids):
            drafted = ",".join(str(t) for t in drafts[i].tolist())
            f.write(f"{req_id} {int(anchors[i])} {int(bonus[i])} {drafted}\n")


class DFlyProposer(DFlashProposer):
    """Drafts each request's block with Hy4-Flash's DFly drafter."""

    draft_model: HYV4FlashDFlyForCausalLM | None
    # The token the drafter writes for a draft it skips, which the runner
    # verifies as no draft (`TPU_HY4_DFLY_SKIP_BELOW`); None skips none.
    skipped_draft_token_id: int | None = None

    def __init__(self, runner: TPUModelRunner, vllm_config: VllmConfig) -> None:
        # Not DFlashProposer's: it reads a DFlash draft's config.
        self.runner = runner
        self.vllm_config = vllm_config
        spec = vllm_config.speculative_config
        assert spec is not None
        self.speculative_config = spec
        self.settings = DFlySettings.from_config(spec.draft_model_config.hf_config)
        self.mask_token_id = self.settings.mask_token_id
        self._target_layer_ids = []
        # Sharded like the target, the draft emits the target's collectives.
        self._draft_replicated = False
        self._draft_tp_matches_target = True
        self._max_model_len = vllm_config.model_config.max_model_len
        self.draft_model = None
        self._draft_has_moe_cache = False
        self._draft_attn_layer_names = None
        self.draft_chunks = None
        self._static_attn_tensors_cache = {}
        self._dummy_kv_input_cache = {}
        self._zero_draft_lengths_cache = {}
        text = vllm_config.model_config.hf_text_config
        self._group_size = text.compressed_indexer_compress_ratio
        # Wide enough for any target selection; zero past the target's.
        block = vllm_config.cache_config.block_size
        self._words = mask_words(-(-(self._max_model_len + block) // self._group_size))
        self._snapshots: tuple[torch.Tensor, ...] = ()
        # Draft skipping and the token memory (`load_model`).
        self._skip_below: torch.Tensor | None = None
        self._drafter_drafts = 0
        # Draft counts after which the memory may continue the drafts.
        self._splice_points: tuple[int, ...] = ()
        self._history: torch.Tensor | None = None
        # Each request's own memory outcomes (with the memory).
        self._local: torch.Tensor | None = None
        self._rates = self._calibration = self._route_state = torch.empty(0)
        self._slots: dfly_memory.SlotTable | None = None
        self._row_slots: tuple[tuple[int, ...], torch.Tensor] = ((), torch.empty(0))
        # The token memory's SparseCore search ops, if it searches there: at
        # the anchor, and continuing the drafter's drafts (the splice).
        self._memory_sc: Any = None
        self._splice_sc: Any = None
        # TPU_HY4_DFLY_DUMP: whether the draft program returns the slot
        # states, the files rank 0 appends them to, and the requests of the
        # chunk being drafted.
        self._dump_states = False
        self._dump_path = ""
        self._dump_req_ids: list[str] = []
        # TPU_HY4_DFLY_TREE: the survival a second path's drafts keep above,
        # its costs `[3]` (TPU_HY4_DFLY_TREE_COST and the two after it), the
        # draft bucket whose program drafts it, and the latest proposal's
        # paths (`dfly_memory.tree_branch`) with the requests of their rows.
        self._tree_cut: torch.Tensor | None = None
        self._tree_cost: torch.Tensor | None = None
        # TPU_HY4_DFLY_TREE_MAX_CONTEXT, and whether this step's request is
        # within it: the draft bucket then runs the program that drafts a
        # second path, else the one that doesn't (no work for the path).
        self._tree_max_context = 0
        self._tree_active = True
        self._tree_bucket = 0
        self._tree: tuple[torch.Tensor, torch.Tensor] | None = None
        self._tree_req_ids: list[str] = []

    def _query_block_size(self, K: int) -> int:
        """1 anchor + a mask slot per draft the drafter proposes: K, or with
        draft skipping `TPU_HY4_DFLY_DRAFTER_DRAFTS`, whose later slots in
        the verify window only the token memory fills."""
        drafts = (
            envs.TPU_HY4_DFLY_DRAFTER_DRAFTS if envs.TPU_HY4_DFLY_SKIP_DRAFTS else 0
        )
        return min(K, drafts or K) + 1

    def load_model(self, target_model: Any) -> None:
        """Load the draft and tie each draft layer to its target layers."""
        if self.runner.most_model_len is not None:
            raise NotImplementedError(
                "DFly reads the target's selections at max_model_len width: "
                "unset VLLM_TPU_MOST_MODEL_LEN"
            )
        self._load_draft_model()
        draft = cast(HYV4FlashDFlyForCausalLM, self.draft_model)
        draft.model.block_size = self.block_size
        draft.bind_target(target_model)
        if envs.TPU_HY4_DFLY_MEMORY and not envs.TPU_HY4_DFLY_SKIP_DRAFTS:
            raise NotImplementedError(
                "TPU_HY4_DFLY_MEMORY routes drafts by their survival: set "
                "TPU_HY4_DFLY_SKIP_DRAFTS=1"
            )
        if envs.TPU_HY4_DFLY_TREE:
            if not envs.TPU_HY4_DFLY_SKIP_DRAFTS:
                raise NotImplementedError(
                    "TPU_HY4_DFLY_TREE cuts second paths by their survival: set "
                    "TPU_HY4_DFLY_SKIP_DRAFTS=1"
                )
            # The drafter applies a won step's KV page copy back (`tree.py`).
            draft.model.tree_pages = target_model.model.tree_pages
            target_model.model.tree_shared = tuple(self.settings.kv_layers)
        if envs.TPU_HY4_DFLY_SKIP_DRAFTS:
            if not envs.TPU_HY4_DFLY_INT8_HEAD:
                raise NotImplementedError(
                    "TPU_HY4_DFLY_SKIP_DRAFTS reads the int8 head's "
                    "probabilities: set TPU_HY4_DFLY_INT8_HEAD=1"
                )
            # The mask token: the drafter's own placeholder, which no draft
            # needs. A real draft of it is only verified as none.
            device = self.runner.device
            self._skip_below = torch.tensor(
                envs.TPU_HY4_DFLY_SKIP_BELOW, dtype=torch.float32, device=device
            )
            target_model.model.skipped_draft_token_id = self.mask_token_id
            self.skipped_draft_token_id = self.mask_token_id
            num_drafts = self.speculative_config.num_speculative_tokens
            self._drafter_drafts = self.block_size - 1
            # Every rank runs the program that returns the states; one writes.
            self._dump_states = bool(envs.TPU_HY4_DFLY_DUMP)
            if self._dump_states and get_tensor_model_parallel_rank() == 0:
                self._dump_path = envs.TPU_HY4_DFLY_DUMP
            if envs.TPU_HY4_DFLY_TREE:
                self._tree_cut = torch.tensor(
                    envs.TPU_HY4_DFLY_TREE_CUT, dtype=torch.float32, device=device
                )
                costs = (
                    envs.TPU_HY4_DFLY_TREE_COST,
                    envs.TPU_HY4_DFLY_TREE_COST_PER_1K,
                    envs.TPU_HY4_DFLY_TREE_NODE_COST,
                )
                self._tree_cost = torch.tensor(
                    costs, dtype=torch.float32, device=device
                )
                self._tree_bucket = self.draft_forward_buckets()[0]
                self._tree_max_context = envs.TPU_HY4_DFLY_TREE_MAX_CONTEXT
                # The target's second-path steps: one request's window and
                # the path's in the smallest bucket that holds both.
                tree.check_compaction(
                    min(
                        p
                        for p in self.runner.num_tokens_paddings
                        if p >= 2 * (num_drafts + 1)
                    )
                )
            if envs.TPU_HY4_DFLY_MEMORY:
                self._splice_points = dfly_memory.splice_points(
                    self._drafter_drafts, num_drafts, MEMORY_MAX_N
                )
                if envs.TPU_HY4_DFLY_MEMORY_SC and get_sparse_core_info() is not None:
                    self._memory_sc = dfly_memory.sc_lookup_op(
                        MEMORY_MIN_N, MEMORY_MAX_N, num_drafts
                    )
                    if self._splice_points:
                        self._splice_sc = dfly_memory.sc_lookup_op(
                            MEMORY_MIN_N,
                            MEMORY_MAX_N,
                            num_drafts - min(self._splice_points),
                            self._drafter_drafts,
                        )
            self.reset_routing()
        target_layers = target_model.model.layers
        registered = self.vllm_config.compilation_config.static_forward_context
        names = []
        for layer, target in zip(
            draft.model.layers, self.settings.kv_layers, strict=True
        ):
            mla = layer.self_attn.mla_attn
            # The target's cache and metadata, under the target's name; no
            # cache of its own.
            del registered[mla.layer_name]
            mla.layer_name = target_layers[target].self_attn.mla_attn.layer_name
            names.append(mla.layer_name)
        self._draft_attn_layer_names = set(names)
        rows = self.runner.max_num_tokens
        for index in set(self.settings.index_layers):
            target_layers[index].self_attn.keep_selections(rows, self._words)
        self._snapshots = tuple(
            target_layers[index].self_attn.selection_snapshot
            for index in self.settings.index_layers
        )

    def reset_routing(self) -> None:
        """The route state, the learned rates and the token memory as at
        start. Per request slot (and a scratch slot for padding rows): the
        route state and, with the memory, the request's tokens. The
        warm-up's steps (`HYV4FlashHooks.after_warmup`) leave their
        synthetic tokens and outcomes behind, which differ between the
        tensor-parallel ranks: every rank must draft alike. Without draft
        skipping (`load_model`), nothing routes."""
        if not envs.TPU_HY4_DFLY_SKIP_DRAFTS:
            return
        device = self.runner.device
        num_drafts = self.speculative_config.num_speculative_tokens
        slots = self.vllm_config.scheduler_config.max_num_seqs
        self._slots = dfly_memory.SlotTable(slots)
        self._row_slots = ((), torch.empty(0))
        self._rates = dfly_memory.initial_rates(device)
        self._calibration = dfly_memory.initial_calibration(num_drafts, device)
        self._route_state = dfly_memory.initial_route_state(
            slots + 1, num_drafts, device
        )
        if envs.TPU_HY4_DFLY_MEMORY:
            # Rows of whole SparseCore scan chunks.
            width = -(-self._max_model_len // CHUNK) * CHUNK
            self._history = torch.full(
                (slots + 1, width), -1, dtype=torch.int32, device=device
            )
            self._local = dfly_memory.initial_local_rates(slots + 1, device)

    def _draft_request_distribution(self, num_reqs: int) -> list[int]:
        # Every request is one verify-length block: the MLA kernel's verify
        # pass (or its prefill pass, without static verify windows).
        return [0, num_reqs, num_reqs]

    def _update_context_kv(self, chunks: list[DraftChunkInputs]) -> int:
        # The draft reads the target's cache: no context pass.
        return 0

    def prepare_prefill_handoff(self) -> None:
        raise NotImplementedError("DFly does not hand prefills over")

    @torch.no_grad()
    def propose(
        self,
        sampled_token_ids: list[list[int]] | None,
        discard_sampled_tokens_req_indices: list[int],
        num_rejected_tokens_np: np.ndarray | None,
        scheduler_output: Any,
        return_device: bool = False,
        next_tokens_per_chunk: list[torch.Tensor] | None = None,
        device_seed: list[torch.Tensor] | None = None,
    ) -> list[list[int]] | list[torch.Tensor]:
        """As `DFlashProposer.propose`: one `[rows, K]` tensor per chunk with
        `return_device`, else the drafts of each live request."""
        if self.runner.input_batch.num_reqs == 0:
            return []
        chunks = self.draft_chunks
        if not chunks:
            raise RuntimeError("DFly propose called but no draft chunks captured.")
        if len(chunks) > 1:
            raise NotImplementedError(
                f"DFly reads the selections of the step's one target forward; "
                f"this step ran {len(chunks)}"
            )
        drafts = []
        for i, chunk in enumerate(chunks):
            next_tokens = next_tokens_per_chunk[i] if next_tokens_per_chunk else None
            seed = device_seed[i] if device_seed is not None else None
            drafts.append(self._draft_chunk(chunk, next_tokens, seed))
        if return_device:
            return drafts
        out: list[list[int]] = []
        for tokens, chunk in zip(drafts, chunks, strict=True):
            out.extend(tokens.cpu().tolist()[: chunk.num_reqs])
        return out

    def _draft_chunk(
        self,
        chunk: DraftChunkInputs,
        next_tokens: torch.Tensor | None,
        seed: torch.Tensor | None,
    ) -> torch.Tensor:
        block = self.block_size
        padded_len = self._get_padded_len(chunk.num_reqs * block)
        positions = chunk.position_ids
        if positions.dim() > 1:
            positions = positions[0]
        assert chunk.hidden_states is not None
        args = (
            chunk.attn_ctx.query_start_loc,
            positions,
            self._chunk_num_reqs_device(chunk),
            chunk.hidden_states,
            self._snapshots,
            block,
            padded_len,
        )
        if next_tokens is not None:
            lengths = chunk.draft_lengths
            if lengths is None:
                lengths = self._zero_draft_lengths(chunk.num_reqs)
            inputs = self._tpu_build_dfly_inputs_next_tokens(
                next_tokens, lengths, *args
            )
        elif seed is not None:
            inputs = self._tpu_build_dfly_inputs_seed(seed, *args)
        else:
            raise RuntimeError("DFly propose needs the step's tokens on device")
        input_ids, positions, seq_lens, active, hidden, words, bonus = inputs
        route = None
        if self._skip_below is not None:
            route = self._route_inputs(chunk, next_tokens, args, inputs)
        metadata = self._build_draft_attn_metadata(chunk, padded_len, seq_lens)
        token_padding.mark_padding(chunk.num_reqs * block, padded_len)
        return self._draft(
            metadata, active, input_ids, positions, hidden, words, bonus, route
        )

    def _route_inputs(
        self,
        chunk: DraftChunkInputs,
        next_tokens: torch.Tensor | None,
        args: tuple,
        inputs: tuple[torch.Tensor, ...],
    ) -> tuple[torch.Tensor, ...]:
        """The drafter program's inputs for routing and skipping: the skip
        threshold, the token memory's history (or None), the learned rates,
        the per-slot route state and each row's slot, after this step's
        memory writes and calibration."""
        assert self._skip_below is not None and self._slots is not None
        block, padded_len = args[-2], args[-1]
        rows = padded_len // block
        scratch = self._slots.num_slots
        req_ids = self.runner.input_batch.req_ids[
            chunk.start_index : chunk.start_index + chunk.num_reqs
        ]
        slots, new = self._slots.rows(self.runner.requests, cast(list[str], req_ids))
        if self._dump_states:
            self._dump_req_ids = list(cast(list[str], req_ids))
        if self._tree_cut is not None:
            self._tree = None
            self._tree_req_ids = list(cast(list[str], req_ids))
            limit = self._tree_max_context
            self._tree_active = not limit or int(self.runner.positions_np[0]) <= limit
        device = self.runner.device
        padded = tuple(slots + [scratch] * (rows - len(slots)))
        if padded != self._row_slots[0]:
            # Uploaded only when the batch's requests change.
            self._row_slots = (
                padded,
                torch.tensor(padded, dtype=torch.int32).to(device),
            )
        row_slots = self._row_slots[1]
        if new and self._history is not None:
            assert self._local is not None
            cleared = torch.tensor(
                new + [scratch] * (rows - len(new)), dtype=torch.int32
            ).to(device)
            self._history, self._local = _tpu_clear_rows(
                self._history, self._local, cleared
            )
        _, positions, _, active, _, _, bonus = inputs
        lengths = chunk.draft_lengths
        if lengths is None:
            lengths = self._zero_draft_lengths(chunk.num_reqs)
        out = _tpu_memory_write(
            self._history,
            self._rates,
            self._calibration,
            self._local,
            self._route_state,
            row_slots,
            chunk.input_ids,
            chunk.position_ids
            if chunk.position_ids.dim() == 1
            else chunk.position_ids[0],
            chunk.attn_ctx.query_start_loc,
            self._chunk_num_reqs_device(chunk),
            positions,
            active,
            bonus,
            next_tokens,
            lengths,
            block,
        )
        self._history, self._rates, self._calibration, self._local = out
        return (
            self._skip_below,
            self._history,
            self._rates,
            self._calibration,
            self._local,
            self._route_state,
            row_slots,
        )

    def _draft(
        self,
        metadata: dict[str, AttentionMetadata],
        active: torch.Tensor,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        hidden: torch.Tensor,
        words: torch.Tensor,
        bonus: torch.Tensor,
        route: tuple[torch.Tensor, ...] | None = None,
    ) -> torch.Tensor:
        """`[rows, K]` drafts; the draft layers' metadata with the block
        tables of rows that are not `active` on the null block. With `route`
        (`_route_inputs`), routed and skipped."""
        nulled: dict[int, AttentionMetadata] = {}
        for name, md in metadata.items():
            if id(md) not in nulled:
                tables = _null_rows(md.block_tables, active, md.seq_lens.shape[0])
                nulled[id(md)] = dataclasses.replace(md, block_tables=tables)
            metadata[name] = nulled[id(md)]
        num_tokens = input_ids.shape[0]
        with (
            set_forward_context(
                metadata,
                self.vllm_config,
                num_tokens=num_tokens,
                num_tokens_across_dp=self.runner._dp_num_tokens_across_dp(num_tokens),
            ),
            set_vllm_model_wrapper_context(
                mesh=self.runner.mesh, vllm_config=self.vllm_config
            ),
            # A trace per bucket: the all-reduces take the model's Pallas
            # kernels, which pick theirs by the token count.
            shape_variants.static_token_count(),
        ):
            out = self._tpu_draft_and_sample(
                input_ids, positions, hidden, words, bonus, route
            )
        if route is None:
            return out
        out, self._route_state, *rest = out
        if self._drafts_tree(input_ids.shape[0]):
            depth, path, *rest = rest
            self._tree = (depth, path)
        if self._dump_states:
            self._dump_rows(positions, bonus, out, rest[0])
        return out

    def _drafts_tree(self, num_tokens: int) -> bool:
        """Whether the draft program of `num_tokens` drafts a second path:
        the draft bucket's, while the step's request is within
        TPU_HY4_DFLY_TREE_MAX_CONTEXT."""
        return (
            self._tree_cut is not None
            and num_tokens == self._tree_bucket
            and self._tree_active
        )

    @property
    def tree_drafts(self) -> bool:
        """Whether the drafter drafts second paths (TPU_HY4_DFLY_TREE)."""
        return self._tree_cut is not None

    def tree_path(self, req_id: str) -> tuple[torch.Tensor, torch.Tensor] | None:
        """The second path the latest proposal drafted for `req_id`, `([1]
        depth, [1, K] drafts)` (`dfly_memory.tree_branch`), when that
        proposal drafted that one request alone; else None."""
        if self._tree is None or self._tree_req_ids != [req_id]:
            return None
        depth, path = self._tree
        return depth[:1], path[:1]

    def _dump_rows(
        self,
        positions: torch.Tensor,
        bonus: torch.Tensor,
        drafts: torch.Tensor,
        states: torch.Tensor,
    ) -> None:
        """Appends the drafted chunk's request rows to the TPU_HY4_DFLY_DUMP
        files (rank 0)."""
        req_ids, self._dump_req_ids = self._dump_req_ids, []
        if not self._dump_path or not req_ids:
            return
        rows, block, n = bonus.shape[0], self.block_size, len(req_ids)
        append_training_rows(
            self._dump_path,
            req_ids,
            positions[: rows * block].view(rows, block)[:n, 0].cpu(),
            bonus[:n].cpu(),
            drafts[:n].cpu(),
            states.view(rows, block, -1)[:n, 1:].cpu(),
        )

    def _memory_drafts_verified(self, num_tokens: int) -> bool:
        """Whether the draft program of the `num_tokens` bucket routes the
        token memory's drafts: always, but under vLLM's batch-size draft
        schedule only if the fewest requests whose blocks pad to the bucket
        verify more drafts than the drafter makes (the memory's drafts
        continue past them, `dfly_memory.splice_points`; at or below them it
        adds no acceptance and costs its SparseCore calls)."""
        spec = self.speculative_config
        schedule = getattr(spec, "num_speculative_tokens_per_batch_size", None)
        if not schedule:
            return True
        smaller = [p for p in self._draft_token_paddings() if p < num_tokens]
        fewest = (smaller[-1] // self.block_size if smaller else 0) + 1
        verified = next(
            (k for first, last, k in schedule if first <= fewest <= last),
            spec.num_speculative_tokens,
        )
        return verified > self._drafter_drafts

    @tpu_compile
    def _tpu_draft_and_sample(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        hidden: torch.Tensor,
        words: torch.Tensor,
        bonus: torch.Tensor,
        route: tuple[torch.Tensor, ...] | None = None,
    ) -> Any:
        """The draft forward and its greedy drafts, as one program; with
        `route` (`_route_inputs`), the drafter's first drafts, routed against
        the token memory's and skipped (`dfly_memory.route`), and the new
        route state (and the slot states, with TPU_HY4_DFLY_DUMP). The
        memory's search at the anchor runs first: on the
        SparseCores it overlaps the drafter's forward; its continuation of the
        drafts (the splice) follows them."""
        draft = cast(HYV4FlashDFlyForCausalLM, self.draft_model)
        if route is None:
            out = draft(input_ids, positions, hidden, words)
            return draft.draft_tokens(out, bonus)
        k = self.speculative_config.num_speculative_tokens
        skip_below, history, rates, calibration, local, state, slots = route
        rows, block = bonus.shape[0], self.block_size
        anchor = positions[: rows * block].view(rows, block)[:, 0]
        if not self._memory_drafts_verified(input_ids.shape[0]):
            # The target verifies no more drafts than the drafter makes:
            # route the drafter's alone, without the SparseCore calls.
            history = None
        if history is None:
            zeros = torch.zeros(rows, dtype=torch.int32, device=bonus.device)
            proposals = (zeros.new_zeros((rows, k)), zeros, zeros)
        else:
            proposals = dfly_memory.lookup(
                history,
                slots,
                anchor,
                min_n=MEMORY_MIN_N,
                max_n=MEMORY_MAX_N,
                length=k,
                sc_op=self._memory_sc,
            )
        out = draft(input_ids, positions, hidden, words)
        tree = self._drafts_tree(input_ids.shape[0])
        branched: tuple[torch.Tensor, ...] | None = None
        if tree:
            drafts, probs, *rest = draft.draft_best_branch(
                out, bonus, self._drafter_drafts
            )
            branched = (rest[0], rest[1], rest[2])
        else:
            drafts, probs = draft.draft_tokens_and_probs(
                out, bonus, self._drafter_drafts
            )
        splice = None
        points = self._splice_points if history is not None else ()
        if history is not None and points:
            # The memory's continuations of the drafts from each splice
            # point, one query per row and point: after the forward, on the
            # SparseCores where they are.
            n = len(points)
            used = torch.tensor(points, dtype=torch.int32, device=drafts.device)
            found = dfly_memory.lookup(
                history,
                slots.repeat(n),
                anchor.repeat(n),
                min_n=MEMORY_MIN_N,
                max_n=MEMORY_MAX_N,
                length=k - min(points),
                sc_op=self._splice_sc,
                tail=drafts.repeat(n, 1),
                tail_len=used.repeat_interleave(rows),
            )
            splice = tuple(x.view(n, rows, -1).transpose(0, 1) for x in found)
            splice = (splice[0], splice[1][..., 0], splice[2][..., 0])
        drafts = F.pad(drafts, (0, k - drafts.shape[1]))
        drafts, new_state = dfly_memory.route(
            drafts,
            probs,
            *proposals,
            rates,
            calibration,
            slots < state.shape[0] - 1,
            None if local is None else local[slots.to(torch.int64)],
            splice,
            skip_below=skip_below,
            splice_points=points,
            skipped_token=self.mask_token_id,
        )
        state = state.index_put((slots.to(torch.int64),), new_state)
        result: tuple[torch.Tensor, ...] = (drafts, state)
        if branched is not None:
            assert self._tree_cut is not None and self._tree_cost is not None
            result += dfly_memory.tree_branch(
                drafts,
                probs,
                *branched,
                cut=self._tree_cut,
                skipped_token=self.mask_token_id,
                cost=self._tree_cost,
                context=anchor,
            )
        if self._dump_states:
            result += (out[: rows * block],)
        return result

    @torch.no_grad()
    def precompile(self) -> None:
        if self.draft_model is None:
            return
        with self.runner._precompile_timed("drafter first pass"):
            for num_tokens in self.draft_forward_buckets():
                self._dummy_draft_forward(num_tokens, use_max_model_len=True, sync=True)
            if self._tree_cut is not None and self._tree_max_context:
                # The draft bucket's program without the second path.
                self._tree_active = False
                try:
                    self._dummy_draft_forward(
                        self._tree_bucket, use_max_model_len=True, sync=True
                    )
                finally:
                    self._tree_active = True

    def _dummy_draft_forward(
        self, num_tokens: int, use_max_model_len: bool, sync: bool
    ) -> None:
        """One draft forward on constant dummies at the `num_tokens` bucket;
        `sync` waits on the host."""
        runner, block = self.runner, self.block_size
        rows = num_tokens // block
        device = runner.device
        positions = torch.zeros(num_tokens, dtype=torch.int32, device=device)
        query_start_loc, distribution = self._get_static_attn_tensors(rows)
        metadata = self._build_attn_metadata_for_draft(
            num_reqs=rows,
            start_index=0,
            use_max_model_len=use_max_model_len,
            seq_lens=torch.full((rows,), block, dtype=torch.int32, device=device),
            query_start_loc=query_start_loc,
            request_distribution=distribution,
            position_ids_override=positions,
            padded_num_reqs=rows,
        )
        token_padding.mark_padding(0, num_tokens)
        hidden_size = self.vllm_config.model_config.get_hidden_size()
        layers = self.settings.num_layers
        route = None
        if self._skip_below is not None:
            scratch = self._route_state.shape[0] - 1
            route = (
                self._skip_below,
                self._history,
                self._rates,
                self._calibration,
                self._local,
                self._route_state,
                torch.full((rows,), scratch, dtype=torch.int32, device=device),
            )
        tokens = self._draft(
            metadata,
            torch.zeros(rows, dtype=torch.bool, device=device),
            torch.zeros(num_tokens, dtype=torch.int32, device=device),
            positions,
            torch.zeros(
                (num_tokens, hidden_size),
                dtype=self.vllm_config.model_config.dtype,
                device=device,
            ),
            torch.zeros(
                (layers, num_tokens, 1, self._words), dtype=torch.int32, device=device
            ),
            torch.zeros(rows, dtype=torch.int32, device=device),
            route,
        )
        synchronize_tensors(tokens, wait=sync)

    @tpu_compile
    def _tpu_build_dfly_inputs_next_tokens(
        self,
        next_tokens: torch.Tensor,
        draft_lengths: torch.Tensor,
        query_start_loc: torch.Tensor,
        position_ids: torch.Tensor,
        num_reqs: torch.Tensor,
        target_hidden: torch.Tensor,
        snapshots: tuple[torch.Tensor, ...],
        block_size: int,
        padded_len: int,
    ) -> tuple[torch.Tensor, ...]:
        """The blocks after a step that sampled `next_tokens` (`[rows, K +
        1]`, `INVALID_TOKEN_ID` past each request's accepted tokens)."""
        rows = padded_len // block_size
        next_tokens = fit_rows(next_tokens, rows, INVALID_TOKEN_ID).to(torch.int32)
        safe, valid, start, last = self._request_window_bounds(
            query_start_loc, position_ids, num_reqs, rows
        )
        num_valid = (next_tokens != INVALID_TOKEN_ID).sum(dim=1, dtype=torch.int32)
        column = torch.clamp(num_valid, min=1) - 1
        bonus = next_tokens.gather(1, column.unsqueeze(1)).squeeze(1)
        bonus = torch.where(bonus == INVALID_TOKEN_ID, self.mask_token_id, bonus)
        # A verify window's bonus comes from its last accepted query, at the
        # position after its accepted tokens; a prompt chunk's (or a step
        # without drafts) from its last query.
        verify = draft_lengths[safe] > 0
        source = torch.where(
            verify, query_start_loc[safe] + column, query_start_loc[safe + 1] - 1
        )
        anchor = torch.where(
            verify.unsqueeze(1), start + num_valid.unsqueeze(1), last + 1
        )
        return self._dfly_blocks(
            bonus,
            anchor,
            source,
            valid,
            target_hidden,
            snapshots,
            block_size,
            padded_len,
        )

    @tpu_compile
    def _tpu_build_dfly_inputs_seed(
        self,
        seed: torch.Tensor,
        query_start_loc: torch.Tensor,
        position_ids: torch.Tensor,
        num_reqs: torch.Tensor,
        target_hidden: torch.Tensor,
        snapshots: tuple[torch.Tensor, ...],
        block_size: int,
        padded_len: int,
    ) -> tuple[torch.Tensor, ...]:
        """The blocks after a step without drafts that sampled `seed`
        (`[rows]`), each from its request's last query."""
        rows = padded_len // block_size
        bonus = fit_rows(seed, rows, 0).to(torch.int32)
        safe, valid, _, last = self._request_window_bounds(
            query_start_loc, position_ids, num_reqs, rows
        )
        source = query_start_loc[safe + 1] - 1
        return self._dfly_blocks(
            bonus,
            last + 1,
            source,
            valid,
            target_hidden,
            snapshots,
            block_size,
            padded_len,
        )

    def _dfly_blocks(
        self,
        bonus: torch.Tensor,
        anchor: torch.Tensor,
        source: torch.Tensor,
        valid: torch.Tensor,
        target_hidden: torch.Tensor,
        snapshots: tuple[torch.Tensor, ...],
        block_size: int,
        padded_len: int,
    ) -> tuple[torch.Tensor, ...]:
        """Traced inline by both builders: `(input_ids, positions, seq_lens,
        active, target_hidden, words, bonus)` from each row's bonus,
        `[rows, 1]` anchor, source row and live mask."""
        active = (valid.squeeze(1) > 0) & (
            anchor.squeeze(1) + block_size <= self._max_model_len
        )
        base = torch.where(active.unsqueeze(1), anchor, 0).to(torch.int32)
        input_ids, positions, seq_lens = self._layout_draft_block(
            bonus, base, block_size, padded_len, self.mask_token_id
        )
        source = torch.clamp(source, min=0)

        def per_token(rows: torch.Tensor) -> torch.Tensor:
            # Each request's row on each of its block's tokens, then zeros.
            tokens = rows.repeat_interleave(block_size, dim=0)
            pad = [0] * (2 * (tokens.dim() - 1)) + [0, padded_len - tokens.shape[0]]
            return F.pad(tokens, pad)

        words = [
            per_token(
                with_block_groups(
                    snapshot[source], base.squeeze(1), block_size, self._group_size
                )
            )
            for snapshot in snapshots
        ]
        return (
            input_ids,
            positions,
            seq_lens,
            active,
            per_token(target_hidden[source]),
            torch.stack(words),
            bonus,
        )


@tpu_compile
def _tpu_clear_rows(
    history: torch.Tensor, local: torch.Tensor, slots: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    return dfly_memory.clear_rows(history, local, slots)


@tpu_compile
def _tpu_memory_write(
    history: torch.Tensor | None,
    rates: torch.Tensor,
    calibration: torch.Tensor,
    local: torch.Tensor | None,
    route_state: torch.Tensor,
    row_slots: torch.Tensor,
    input_ids: torch.Tensor,
    position_ids: torch.Tensor,
    query_start_loc: torch.Tensor,
    num_reqs: torch.Tensor,
    block_positions: torch.Tensor,
    active: torch.Tensor,
    bonus: torch.Tensor,
    next_tokens: torch.Tensor | None,
    draft_lengths: torch.Tensor,
    block_size: int,
) -> tuple[torch.Tensor | None, torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """The routing state after a target forward (`dfly_memory`): the rates,
    calibration and requests' own memory rates (`local`, with the memory)
    updated with the step's verify outcomes, and with a token `history` the
    step's tokens and each block's bonus written."""
    rows = bonus.shape[0]
    scratch = route_state.shape[0] - 1
    slots = torch.where(active, row_slots, scratch)
    if next_tokens is not None:
        # The step's committed tokens: its accepted drafts, then its bonus.
        truth = fit_rows(next_tokens, rows, INVALID_TOKEN_ID).to(torch.int32)
        known = (truth != INVALID_TOKEN_ID).sum(dim=1, dtype=torch.int32)
        verified = fit_rows(draft_lengths, rows, 0) > 0
        rates, calibration, local = dfly_memory.calibrate(
            rates, calibration, route_state, slots, truth, known, verified, local
        )
    if history is None:
        return history, rates, calibration, local
    # The blocks' positions run to the token bucket, past the last block.
    anchor = block_positions[: rows * block_size].view(rows, block_size)[:, 0]
    history = dfly_memory.write_tokens(
        history, row_slots, input_ids, position_ids, query_start_loc, num_reqs
    )
    history = dfly_memory.write_bonus(history, slots, anchor, bonus)
    return history, rates, calibration, local


@tpu_compile
def _null_rows(
    block_tables: torch.Tensor, active: torch.Tensor, num_rows: int
) -> torch.Tensor:
    """Flat `[num_rows * pages]` block tables with the rows that are not
    `active` on block 0, the null block."""
    keep = fit_rows(active.to(block_tables.dtype), num_rows, 0)
    return (block_tables.view(num_rows, -1) * keep.unsqueeze(1)).flatten()
