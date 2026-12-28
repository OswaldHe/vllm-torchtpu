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
"""Hy4-Flash attention: gated MLA with learnable sinks on TPU.

Every layer is MLA (latent 512 + RoPE 64) on TensorCore kernels:
`kernels/mla/prologue.py` turns the hidden states into the absorbed queries
and this step's latents, `kernels/mla/tensorcore_kv_write.py` quantizes the
latents into the paged caches, `hy4_flash_mla`
(`kernels/hy_v4_flash/mla.py`) streams the cache pages with a mask, and
`kernels/mla/gated_output.py` turns its latent output into this chip's share
of the gated o_proj output. A
sliding-window layer attends to its last `sliding_window` positions; a DSA
layer to the groups its IndexPool (`kernels/hy_v4_flash/indexpool.py`)
selects, passed as group bits.
Each head has a learnable sink logit `s` that joins the softmax denominator
(`exp(s - max)`) inside the kernel.
"""

from __future__ import annotations

import functools
from typing import Any, cast

import jax
import torch
from jax.experimental import shard_map
from jax.sharding import PartitionSpec as P
from torch import nn
from torch.tpu import pallas
from vllm.config import VllmConfig, get_current_vllm_config
from vllm.distributed import (
    get_tensor_model_parallel_rank,
    get_tensor_model_parallel_world_size,
    get_tp_group,
)
from vllm.model_executor.layers.attention.attention import get_attention_context
from vllm.model_executor.layers.layernorm import RMSNorm
from vllm.model_executor.layers.linear import (
    ColumnParallelLinear,
    ReplicatedLinear,
    RowParallelLinear,
    UnquantizedLinearMethod,
)
from vllm.model_executor.layers.quantization import QuantizationConfig
from vllm.model_executor.utils import set_weight_attrs

from vllm_torchtpu import envs
from vllm_torchtpu.kernels.hy_v4_flash import (
    dsa_compact_sc,
    indexer_projections,
    indexpool,
)
from vllm_torchtpu.kernels.hy_v4_flash import mla as flash_mla
from vllm_torchtpu.kernels.mla import gated_output as mla_gated_output
from vllm_torchtpu.kernels.mla import prologue as mla_prologue
from vllm_torchtpu.kernels.mla import tensorcore_kv_write
from vllm_torchtpu.kernels.sparse_core.support import get_sparse_core_info
from vllm_torchtpu.layers.adapter.attention import PallasMLAttentionBackendImpl
from vllm_torchtpu.layers.adapter.custom_ops.deepseek_v4.deepseek_v4_indexer import (
    program_verify_q_len,
    static_verify_q_len,
    verify_window_plan,
)
from vllm_torchtpu.layers.adapter.custom_ops.mla_attention_op import (
    VllmTPUMLAAttention,
)
from vllm_torchtpu.layers.adapter.linear_common import KEEP_VLLM_LAYOUT_ATTR
from vllm_torchtpu.layers.adapter.quantization.configs import (
    should_quantize_on_load,
)
from vllm_torchtpu.models.hy_v4_flash import sequence_parallel as seqpar
from vllm_torchtpu.models.hy_v4_flash.all_reduce import gated_output_all_reduce
from vllm_torchtpu.models.hy_v4_flash.config import HYV4FlashTextConfig
from vllm_torchtpu.models.hy_v4_flash.entry import (
    sparse_core_compact_runs,
    sparse_core_select_share,
)
from vllm_torchtpu.models.hy_v4_flash.param_bank import stacked_entries
from vllm_torchtpu.models.vllm.vllm_model_wrapper_context import (
    get_vllm_model_wrapper_context,
)

_OPS: dict[str, Any] = {}
# KV tokens per block of the MLA's prefill and verify calls (its default),
# to which the compact verify pages are filled.
_COMPACT_BKV = 512
# The most tokens whose latents the attention call writes into the caches
# itself: a one-request step saves the write's call. At 96 requests (1,024
# tokens) the merged call left XLA's weight prefetches 0.3 ms more to wait
# for in a forward.
FUSED_WRITE_TOKENS = 256


def rope_interleaved(
    x: torch.Tensor, positions: torch.Tensor, inv_freq: torch.Tensor
) -> torch.Tensor:
    """GPT-J (interleaved pair) RoPE over the last dim of `x`.

    `x` is `[T, ..., rope_dim]`; cos/sin are rounded to `x`'s dtype like
    vLLM's rotary cache, the rotation runs in f32.
    """
    freqs = positions.to(torch.float32)[:, None] * inv_freq[None, :]
    cos = freqs.cos().to(x.dtype).to(torch.float32)
    sin = freqs.sin().to(x.dtype).to(torch.float32)
    # Broadcast over the middle dims without reading the token count, which
    # the shape-variant traces must not do (`compilation/shape_variants.py`).
    for _ in range(x.dim() - 2):
        cos, sin = cos.unsqueeze(1), sin.unsqueeze(1)
    x = x.to(torch.float32)
    even, odd = x[..., 0::2], x[..., 1::2]
    out = torch.stack((even * cos - odd * sin, odd * cos + even * sin), dim=-1)
    return out.flatten(-2)


def keeps_unquantized_weights(*linears: nn.Module) -> bool:
    """Whether every linear keeps its weight unquantized: neither FP8 from the
    checkpoint nor quantized on load (`QUANTIZE_ON_LOAD_PREFIXES`)."""
    return all(
        isinstance(linear.quant_method, UnquantizedLinearMethod) for linear in linears
    )


def _indexer_projections_op(eps: float):
    """IndexPool's projections op (`kernels/hy_v4_flash/indexer_projections.py`)
    for a key norm with epsilon `eps`."""
    key = f"pallas::hy4_flash_indexer_projections_e{eps:.3g}"
    key = key.replace(".", "p").replace("-", "m")
    if key in _OPS:
        return _OPS[key]

    def run(
        q_c: jax.Array,
        x: jax.Array,
        w_query: jax.Array,
        w_head: jax.Array,
        w_key: jax.Array,
        key_norm: jax.Array,
    ) -> tuple[jax.Array, jax.Array, jax.Array]:
        return indexer_projections.indexer_projections(
            q_c, x, w_query, w_head, w_key, key_norm, eps=eps
        )

    op = pallas.jax_op(key, run)

    def fake(q_c, x, w_query, w_head, w_key, key_norm):
        tokens = x.shape[0]
        return (
            q_c.new_empty((tokens, w_query.shape[0])),
            x.new_empty((tokens, w_head.shape[0])),
            x.new_empty((tokens, w_key.shape[0])),
        )

    op.register_fake(fake)
    _OPS[key] = op
    return op


def _mla_prologue_op(eps: float, block_tokens: int = 512):
    """The fused MLA prologue op (`kernels/mla/prologue.py`) for norms with
    epsilon `eps`, `block_tokens` tokens a grid step. It writes `q_pe` in the
    MLA kernel's 128 lanes, zeros past the RoPE dims, so the MLA call pads
    nothing. It takes the stacks of the layers' RoPE frequencies and norm
    weights and the layer's indices in them (`param_bank.stacked_entries`)."""
    key = f"pallas::mla_prologue_e{eps:.3g}".replace(".", "p").replace("-", "m")
    if block_tokens != 512:
        key += f"_b{block_tokens}"
    if key in _OPS:
        return _OPS[key]

    def run(
        x: jax.Array,
        positions: jax.Array,
        inv_freq: jax.Array,
        q_norm: jax.Array,
        kv_norm: jax.Array,
        w_kv_a: jax.Array,
        w_q_a: jax.Array,
        w_q_b: jax.Array,
        w_uk_t: jax.Array,
        indices: jax.Array,
    ) -> tuple[jax.Array, ...]:
        return mla_prologue.mla_prologue(
            x,
            positions,
            inv_freq,
            q_norm,
            kv_norm,
            w_kv_a,
            w_q_a,
            w_q_b,
            w_uk_t,
            indices,
            eps=eps,
            block_tokens=block_tokens,
            q_pe_lanes=flash_mla.ROPE_LANES,
        )

    op = pallas.jax_op(key, run)

    def fake(
        x, positions, inv_freq, q_norm, kv_norm, w_kv_a, w_q_a, w_q_b, w_uk_t, indices
    ):
        tokens = x.shape[0]
        heads, _, latent = w_uk_t.shape
        rope = w_kv_a.shape[0] - latent
        return (
            x.new_empty(tokens, w_q_a.shape[0]),
            x.new_empty(tokens, heads, latent),
            x.new_empty(tokens, heads, flash_mla.ROPE_LANES),
            x.new_empty(tokens, latent),
            x.new_empty(tokens, rope),
        )

    op.register_fake(fake)
    _OPS[key] = op
    return op


def _mla_gated_output_op():
    """The fused gated output op (`kernels/mla/gated_output.py`): this
    chip's share of `o_proj(up_project(attn) * sigmoid(linear_gate(x)))`."""
    key = "pallas::mla_gated_output"
    if key in _OPS:
        return _OPS[key]

    def run(
        attn: jax.Array,
        x: jax.Array,
        w_uv: jax.Array,
        w_gate: jax.Array,
        w_o: jax.Array,
    ) -> jax.Array:
        return mla_gated_output.mla_gated_output(attn, x, w_uv, w_gate, w_o)

    op = pallas.jax_op(key, run)

    def fake(attn, x, w_uv, w_gate, w_o):
        return x.new_empty(x.shape[0], w_o.shape[0])

    op.register_fake(fake)
    _OPS[key] = op
    return op


def compact_runs(window: int | None) -> int:
    """Runs in which the SparseCores compact the DSA verify windows' KV
    (`dsa_compact_sc.attend_compacted`) for a layer with this sliding window,
    0 for none: only DSA layers (no window), with speculative decoding, on a
    chip with SparseCores."""
    if window is not None or static_verify_q_len(get_current_vllm_config()) is None:
        return 0
    runs = sparse_core_compact_runs()
    return runs if runs and get_sparse_core_info() is not None else 0


def program_compact_runs(runs: int, num_tokens: int) -> int:
    """`runs` (`compact_runs`) in a program of `num_tokens` scheduled tokens,
    0 below `TPU_HY4_DSA_SC_COMPACT_MIN_TOKENS`. A program with any
    SparseCore call idles the TensorCore ~14 us at its start and ~8 us at
    its end (the drafter's ~9 and ~8 us), and its conditionals move XLA's
    weight prefetches. With one request's window that ties at 1k and 8k
    contexts and wins at 80k."""
    return runs if num_tokens >= envs.TPU_HY4_DSA_SC_COMPACT_MIN_TOKENS else 0


def plan_key(plan: dict[int, int] | None) -> str:
    """`verify_window_plan` as an op key part."""
    return "" if plan is None else "_".join(f"{b}x{q}" for b, q in sorted(plan.items()))


def _flash_mla_op(layer: HyFlashMLA, window: int | None):
    """The cache write + masked MLA op, shared by the layers with the same
    head count, scales and window."""
    impl = cast(PallasMLAttentionBackendImpl, layer.impl)
    k_scale = 1.0
    if layer.kv_cache_quantized_dtype is not None:
        _, scale, _ = impl._get_kv_scales(layer)
        k_scale = float(scale) if scale is not None else 1.0
    # The runner leads the requests after the decodes with the full verify
    # windows, `1 + K` queries each, and ends them at `distribution[1]`: in
    # the target's programs, the windows of their token bucket
    # (`verify_window_plan`); in the drafter's, its own `1 + K` blocks.
    verify_q_len = static_verify_q_len(get_current_vllm_config())
    verify_bq = None if verify_q_len is None else -(-verify_q_len // 8) * 8
    plan = None if layer.draft else verify_window_plan(get_current_vllm_config())
    # DSA verify windows over their selected groups, compacted by the
    # SparseCores; the verify call's KV block is the prefill one.
    runs = compact_runs(window)
    sc_info = get_sparse_core_info() if runs else None
    key = f"h{layer.num_heads}_s{layer.scale:.8g}_k{k_scale}_w{window}_v{verify_bq}"
    key += f"_c{runs}_p{plan_key(plan)}"
    if key in _OPS:
        return _OPS[key]
    mesh = get_vllm_model_wrapper_context().mesh
    sm_scale = layer.scale

    def run(nope, rope, ql_nope, q_pe, kv_c, k_pe, *meta_sinks_words):
        seq_lens, tables, qsl, dist, sinks, sink_col, *words = meta_sinks_words
        q_len = program_verify_q_len(verify_q_len, plan, ql_nope.shape[0])
        compact_verify = None
        # Steps of up to FUSED_WRITE_TOKENS tokens write the latents in the
        # attention call (`write`); larger steps, and those whose SparseCore
        # compaction reads the written caches, write them first.
        stages = program_compact_runs(runs, ql_nope.shape[0])
        write = None
        if ql_nope.shape[0] <= FUSED_WRITE_TOKENS and not (stages and words):
            write = (kv_c, k_pe)
        else:
            nope, rope = tensorcore_kv_write.write_kv(
                nope, rope, kv_c, k_pe, seq_lens, tables, qsl, dist, k_scale=k_scale
            )
        if stages and words:
            assert q_len is not None and sc_info is not None
            compact_verify = functools.partial(
                dsa_compact_sc.attend_compacted,
                words=words[0],
                seq_lens=seq_lens,
                block_tables=tables,
                query_start_loc=qsl,
                distribution=dist,
                cache_nope=nope,
                cache_rope=rope,
                verify_q_len=q_len,
                bkv=_COMPACT_BKV,
                stage_pages=dsa_compact_sc.STAGE_TOKENS // nope.shape[1],
                stages=stages,
                sc_info=sc_info,
            )
        out = flash_mla.hy4_flash_mla(
            ql_nope,
            q_pe,
            nope,
            rope,
            seq_lens,
            tables,
            qsl,
            dist,
            sinks,
            sink_col,
            words[0] if words else None,
            window=window,
            sm_scale=sm_scale,
            k_scale=k_scale,
            prefill_bkv=_COMPACT_BKV,
            verify_bq=None if q_len is None else -(-q_len // 8) * 8,
            compact_verify=compact_verify,
            write=write,
        )
        if write is not None:
            out, nope, rope = out
        return nope, rope, out

    def sharded(*args):
        specs = tuple(P() for _ in args)
        return jax.jit(
            shard_map.shard_map(
                run,
                mesh=mesh,
                in_specs=specs,
                out_specs=(P(), P(), P()),
                check_rep=False,
            )
        )(*args)

    if window is None:

        def core(
            nope: jax.Array,
            rope: jax.Array,
            ql_nope: jax.Array,
            q_pe: jax.Array,
            kv_c: jax.Array,
            k_pe: jax.Array,
            seq_lens: jax.Array,
            tables: jax.Array,
            qsl: jax.Array,
            dist: jax.Array,
            sinks: jax.Array,
            sink_col: jax.Array,
            words: jax.Array,
        ) -> tuple[jax.Array, jax.Array, jax.Array]:
            return sharded(
                nope,
                rope,
                ql_nope,
                q_pe,
                kv_c,
                k_pe,
                seq_lens,
                tables,
                qsl,
                dist,
                sinks,
                sink_col,
                words,
            )

    else:

        def core(  # type: ignore[misc]
            nope: jax.Array,
            rope: jax.Array,
            ql_nope: jax.Array,
            q_pe: jax.Array,
            kv_c: jax.Array,
            k_pe: jax.Array,
            seq_lens: jax.Array,
            tables: jax.Array,
            qsl: jax.Array,
            dist: jax.Array,
            sinks: jax.Array,
            sink_col: jax.Array,
        ) -> tuple[jax.Array, jax.Array, jax.Array]:
            return sharded(
                nope,
                rope,
                ql_nope,
                q_pe,
                kv_c,
                k_pe,
                seq_lens,
                tables,
                qsl,
                dist,
                sinks,
                sink_col,
            )

    op = pallas.jax_op(
        f"pallas::hy_v4_flash_mla_{len(_OPS)}", core, donate_argnums=(0, 1)
    )

    def fake(nope, rope, ql_nope, *args, **kwargs):
        return torch.empty_like(nope), torch.empty_like(rope), torch.empty_like(ql_nope)

    op.register_fake(fake)
    _OPS[key] = op
    return op


def _pool_groups(pool_cache: torch.Tensor) -> int:
    """Groups a page of an IndexPool cache holds (`indexpool.pool_groups`)."""
    return indexpool.pool_groups(pool_cache.shape[1], pool_cache.element_size())


def _flash_mla_sharded_op(layer: HyFlashMLA):
    """The cache write and DSA attention over this rank's share of the caches
    (`TPU_HY4_DSA_KV_SHARDS`), shared by the layers with the same head count
    and scales: the output over the rank's keys and its log-sum-exp."""
    impl = cast(PallasMLAttentionBackendImpl, layer.impl)
    k_scale = 1.0
    if layer.kv_cache_quantized_dtype is not None:
        _, scale, _ = impl._get_kv_scales(layer)
        k_scale = float(scale) if scale is not None else 1.0
    shards = layer.kv_shards
    skip_pages = envs.TPU_HY4_DSA_SHARD_SKIP
    # The drafter's layers take their own compaction flags.
    compact_rows = (
        envs.TPU_HY4_DFLY_SHARD_COMPACT
        if layer.draft
        else envs.TPU_HY4_DSA_SHARD_COMPACT
    )
    sc_info = get_sparse_core_info() if compact_rows else None
    compact_bkv = envs.TPU_HY4_DSA_SHARD_COMPACT_BKV
    compact_tokens = envs.TPU_HY4_DSA_SHARD_COMPACT_TOKENS
    window_context = (
        envs.TPU_HY4_DFLY_SHARD_COMPACT_WINDOWS
        if layer.draft
        else envs.TPU_HY4_DSA_SHARD_COMPACT_WINDOWS
    )
    window_tokens = envs.TPU_HY4_DSA_SHARD_COMPACT_WINDOW_TOKENS
    key = f"shard{shards}_h{layer.num_heads}_s{layer.scale:.8g}_k{k_scale}"
    key += "_skip" if skip_pages else ""
    if sc_info is not None:
        key += f"_c{compact_rows}x{compact_bkv}x{compact_tokens}"
        if window_context:
            key += f"_w{window_context}x{window_tokens}"
    if key in _OPS:
        return _OPS[key]
    mesh = get_vllm_model_wrapper_context().mesh
    sm_scale = layer.scale

    def run(nope, rope, ql_nope, q_pe, kv_c, k_pe, seq_lens, tables, qsl, dist, *rest):
        words, rank = rest
        nope, rope = flash_mla.write_kv_sharded(
            nope,
            rope,
            kv_c,
            k_pe,
            seq_lens,
            tables,
            qsl,
            dist,
            rank[0],
            shards=shards,
            k_scale=k_scale,
        )
        out, lse = flash_mla.hy4_flash_mla_sharded(
            ql_nope,
            q_pe,
            nope,
            rope,
            seq_lens,
            tables,
            qsl,
            dist,
            words,
            rank[0],
            shards=shards,
            sm_scale=sm_scale,
            k_scale=k_scale,
            skip_pages=skip_pages,
            compact_prefill=None
            if sc_info is None
            else functools.partial(
                dsa_compact_sc.compact_prefill_blocks,
                shards=shards,
                bq=compact_rows,
                bkv=compact_bkv,
                stage_pages=compact_tokens // nope.shape[1],
                sc_info=sc_info,
            ),
            compact_bq=compact_rows or 16,
            compact_bkv=compact_bkv,
            compact_windows=None
            if sc_info is None or not window_context
            else functools.partial(
                dsa_compact_sc.compact_prefill_blocks,
                shards=shards,
                bq=compact_rows,
                bkv=compact_bkv,
                stage_pages=window_tokens // nope.shape[1],
                sc_info=sc_info,
            ),
            compact_windows_min_context=window_context or 16384,
        )
        return nope, rope, out, lse

    def core(
        nope: jax.Array,
        rope: jax.Array,
        ql_nope: jax.Array,
        q_pe: jax.Array,
        kv_c: jax.Array,
        k_pe: jax.Array,
        seq_lens: jax.Array,
        tables: jax.Array,
        qsl: jax.Array,
        dist: jax.Array,
        words: jax.Array,
        rank: jax.Array,
    ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
        args = (nope, rope, ql_nope, q_pe, kv_c, k_pe, seq_lens, tables, qsl, dist)
        args += (words, rank)
        return jax.jit(
            shard_map.shard_map(
                run,
                mesh=mesh,
                in_specs=tuple(P() for _ in args),
                out_specs=(P(), P(), P(), P()),
                check_rep=False,
            )
        )(*args)

    op = pallas.jax_op(
        f"pallas::hy_v4_flash_mla_shard_{len(_OPS)}", core, donate_argnums=(0, 1)
    )

    def fake(nope, rope, ql_nope, *args, **kwargs):
        lse = ql_nope.new_empty(ql_nope.shape[:2], dtype=torch.float32)
        return (
            torch.empty_like(nope),
            torch.empty_like(rope),
            torch.empty_like(ql_nope),
            lse,
        )

    op.register_fake(fake)
    _OPS[key] = op
    return op


def merge_rank_outputs(
    out: torch.Tensor, lse: torch.Tensor, sinks: torch.Tensor, w_uv: torch.Tensor
) -> torch.Tensor:
    """This rank's heads of the up-projected attention output, from every
    rank's output over its keys (`TPU_HY4_DSA_KV_SHARDS`).

    Each rank up-projects all heads before the reduce-scatter, which then
    moves `v_head_dim` (128) values a head instead of the 512 latents, in
    head-major order.

    Args:
        out: `[T, H, 512]` output over this rank's keys.
        lse: `[T, H]` f32, its log-sum-exp.
        sinks: `[H]` the sink logits, which count once in the denominator.
        w_uv: `[H, 512, V]` bf16 value up-projection of every head.

    Returns:
        `[T, H / n, V]`: the sum over the ranks of each up-projected output
        weighed by its share of the denominator, this rank's heads.
    """
    group = get_tp_group()
    lses = group.all_gather(lse.unsqueeze(0).contiguous(), dim=0)
    # The log of the ranks' sums and the sink's term, by broadcasting: the
    # shape-variant traces must read no token count (`shape_variants`).
    sink = sinks.float()[None, :]
    top = torch.maximum(lses.amax(dim=0), sink)
    total = top + torch.log(torch.exp(lses - top).sum(dim=0) + torch.exp(sink - top))
    weight = torch.exp(lse - total).transpose(0, 1).unsqueeze(-1)
    up = torch.bmm(out.transpose(0, 1), w_uv.to(out.dtype))
    weighted = (up.float() * weight).to(out.dtype)
    local = group.reduce_scatter(weighted.contiguous(), dim=0)
    return local.transpose(0, 1).contiguous()


class HyFlashMLA(VllmTPUMLAAttention):
    """TPU MLA layer whose forward is the Hy4-Flash masked MLA kernel."""

    window: int | None = None
    # The window the runner declares for this layer's KV group
    # (TPU_HY4_WINDOW_KV), or None for a cache over the whole context.
    kv_sliding_window: int | None = None
    # A DFly draft layer: its verify windows are the drafter's `1 + K` blocks.
    draft: bool = False
    # TPU_HY4_DSA_KV_SHARDS: the ranks that split this DSA layer's cache (0:
    # every rank keeps all of it). The layer then attends all `num_heads`
    # heads; `W_UV` keeps this rank's, for the output after the merge.
    kv_shards: int = 0
    # TPU_HY4_DSA_KV_SHARDS: every layer's page holds 1/n of a block, which
    # a window layer's group takes as its block (0: pages of whole blocks).
    kv_token_shards: int = 0

    def process_weights_after_loading(self, *args, **kwargs) -> None:
        super().process_weights_after_loading(*args, **kwargs)
        if self.kv_shards:
            if hasattr(self, "W_UV_scale") or self.W_UV.dtype != torch.bfloat16:
                raise NotImplementedError(
                    "TPU_HY4_DSA_KV_SHARDS needs a bf16 value up-projection"
                )
            # The merge up-projects every head (`merge_rank_outputs`); the
            # output then reads this rank's values through an identity.
            local = self.num_heads // self.kv_shards
            v_dim = self.W_UV.shape[2]
            eye = torch.eye(v_dim, dtype=torch.bfloat16, device=self.W_UV.device)
            self.W_UV_out = nn.Parameter(
                eye.expand(local, v_dim, v_dim).contiguous(), requires_grad=False
            )
            object.__setattr__(self, "_flash_op", _flash_mla_sharded_op(self))
            return
        # Build the op outside the compiled forward (Dynamo cannot trace
        # `pallas.jax_op`).
        object.__setattr__(self, "_flash_op", _flash_mla_op(self, self.window))

    def absorb(self, q_nope: torch.Tensor) -> torch.Tensor:
        """`[T, heads, kv_lora_rank]` queries from `[T, heads, qk_nope_head_dim]`."""
        input_dtype = q_nope.dtype
        ql_nope = torch.bmm(q_nope.transpose(0, 1), self.W_UK_T.to(input_dtype))
        if hasattr(self, "W_UK_T_scale"):
            ql_nope = ql_nope * self.W_UK_T_scale
        return ql_nope.transpose(0, 1).to(input_dtype)

    def forward_with_sinks(
        self,
        ql_nope: torch.Tensor,
        q_pe: torch.Tensor,
        kv_c_normed: torch.Tensor,
        k_pe: torch.Tensor,
        mask_words: torch.Tensor | None,
        sinks: torch.Tensor,
        sink_col: torch.Tensor,
        kv_rank: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """`[T, heads, kv_lora_rank]` latent attention output, or with
        `kv_shards` this rank's heads up-projected `[T, heads / n, v_head_dim]`
        (`merge_rank_outputs`); `out_w_uv` takes either to the values.

        Args:
            ql_nope: `[T, heads, kv_lora_rank]` absorbed queries.
            q_pe: `[T, heads, qk_rope_head_dim]` (RoPE applied).
            kv_c_normed: `[T, kv_lora_rank]`.
            k_pe: `[T, qk_rope_head_dim]` (RoPE applied).
            mask_words: `[T, 1, W]` int32 group bits (DSA layers), or None
                (sliding-window layers).
            sinks: `[heads, L]` f32 stack of the layers' sink logits
                (`param_bank.stacked`).
            sink_col: `[1]` int32: this layer's column of `sinks`.
            kv_rank: `[1]` int32 TP rank, with `kv_shards`.
        """
        attn_metadata, _, kv_cache, _ = get_attention_context(self.layer_name)
        if isinstance(kv_cache, torch.Tensor) and kv_cache.numel() == 0:
            # Memory probe before the cache is bound.
            out = torch.ones_like(ql_nope)
            if self.kv_shards:
                return out[:, : self.out_w_uv.shape[0], : self.out_w_uv.shape[1]]
            return out
        op = self.__dict__["_flash_op"]
        nope_cache, rope_cache = kv_cache
        if self.kv_shards:
            assert mask_words is not None and kv_rank is not None
            new_nope, new_rope, out, lse = op(
                nope_cache,
                rope_cache,
                ql_nope.contiguous(),
                q_pe.contiguous(),
                kv_c_normed.contiguous(),
                k_pe.contiguous(),
                attn_metadata.seq_lens,
                attn_metadata.block_tables,
                attn_metadata.query_start_loc,
                attn_metadata.request_distribution,
                mask_words,
                kv_rank,
            )
            nope_cache.copy_(new_nope)
            rope_cache.copy_(new_rope)
            layer_sinks = torch.index_select(sinks, 1, sink_col)[:, 0]
            return merge_rank_outputs(out, lse, layer_sinks, self.W_UV)
        args = [
            nope_cache,
            rope_cache,
            ql_nope.contiguous(),
            q_pe.contiguous(),
            kv_c_normed.contiguous(),
            k_pe.contiguous(),
            attn_metadata.seq_lens,
            attn_metadata.block_tables,
            attn_metadata.query_start_loc,
            attn_metadata.request_distribution,
            sinks,
            sink_col,
        ]
        if mask_words is not None:
            args.append(mask_words)
        new_nope, new_rope, out = op(*args)
        nope_cache.copy_(new_nope)
        rope_cache.copy_(new_rope)
        return out

    @property
    def out_w_uv(self) -> torch.Tensor:
        """The up-projection of `forward_with_sinks`'s output: `W_UV`, or the
        identity on the values it already holds with `kv_shards`."""
        return self.W_UV_out if self.kv_shards else self.W_UV

    def up_project(self, out: torch.Tensor) -> torch.Tensor:
        """`[T, heads * v_head_dim]` from the latent `[T, heads, kv_lora_rank]`
        attention output (the values, with `kv_shards`)."""
        input_dtype = out.dtype
        out = torch.bmm(out.transpose(0, 1), self.out_w_uv.to(input_dtype))
        if hasattr(self, "W_UV_scale"):
            out = out * self.W_UV_scale
        return out.transpose(0, 1).to(input_dtype).flatten(1)


def _load_sink(param: torch.Tensor, loaded: torch.Tensor) -> None:
    """Keep this rank's heads of the per-head sink logits (all of them in a
    layer that attends every head, `HyFlashMLA.kv_shards`)."""
    local = param.shape[0]
    start = 0 if local == loaded.shape[0] else get_tensor_model_parallel_rank() * local
    param.data.copy_(loaded[start : start + local].to(param.dtype))


class HyFlashIndexer(nn.Module):
    """IndexPool projections and its two side caches (see
    `kernels/hy_v4_flash/indexpool.py`)."""

    def __init__(
        self,
        vllm_config: VllmConfig,
        config: HYV4FlashTextConfig,
        layer_idx: int,
        prefix: str,
    ) -> None:
        super().__init__()
        self.prefix = prefix
        self.ratio = config.compressed_indexer_compress_ratio
        self.num_heads = config.compressed_indexer_num_attention_heads
        self.group_topk = config.compressed_indexer_group_topk
        self.eps = config.rms_norm_eps
        self.theta = config.rope_theta_for_layer(layer_idx)
        dim = indexpool.DIM
        self.query_projection = ReplicatedLinear(
            config.q_lora_rank,
            self.num_heads * dim,
            bias=False,
            prefix=f"{prefix}.query_projection",
        )
        self.head_weight_projection = ReplicatedLinear(
            config.hidden_size,
            self.num_heads,
            bias=False,
            prefix=f"{prefix}.head_weight_projection",
        )
        self.token_key_projection = ReplicatedLinear(
            config.hidden_size, dim, bias=False, prefix=f"{prefix}.token_key_projection"
        )
        self.token_key_norm = RMSNorm(dim, eps=self.eps)
        self.key_value_projection = nn.Module()
        self.key_value_projection.weight = nn.Parameter(
            torch.empty(dim, dim, dtype=torch.float32), requires_grad=False
        )
        self.key_gate_projection = nn.Module()
        self.key_gate_projection.weight = nn.Parameter(
            torch.empty(dim, dim, dtype=torch.float32), requires_grad=False
        )
        self.key_norm = nn.Module()
        self.key_norm.weight = nn.Parameter(
            torch.empty(dim, dtype=torch.float32), requires_grad=False
        )
        self.intra_group_ape = nn.Parameter(
            torch.empty(self.ratio, dim, dtype=torch.float32), requires_grad=False
        )
        self._indexpool_op = self._op()
        # Sequence-parallel steps: each rank selects its own rows' prefill
        # tokens, and the ranks gather them (`forward`).
        self._update_op, self._split_select_op = self._split_ops()
        # One kernel for the three input projections and the key norm when the
        # linears keep bf16 weights.
        projections = (
            self.query_projection,
            self.head_weight_projection,
            self.token_key_projection,
        )
        self.fused_projections = keeps_unquantized_weights(*projections) and all(
            linear.weight.dtype == torch.bfloat16 for linear in projections
        )
        if self.fused_projections:
            self._projections_op = _indexer_projections_op(self.eps)
        # Set by `allocate_caches` once the MLA block count is known.
        self.tail_cache: torch.Tensor | None = None
        self.pool_cache: torch.Tensor | None = None

    def allocate_caches(self, num_blocks: int, block_size: int, device) -> None:
        fp8 = envs.TPU_HY4_INDEXPOOL_FP8
        tile = indexpool.FP8_TILE_GROUPS if fp8 else indexpool.TILE_GROUPS
        if block_size % (tile * indexpool.GROUP):
            raise ValueError(
                f"The KV block size must be a multiple of {tile * indexpool.GROUP}"
            )
        ring = indexpool.ring_rows(static_verify_q_len(get_current_vllm_config()))
        self.tail_cache = torch.zeros(
            (num_blocks, ring, indexpool.DIM),
            dtype=torch.bfloat16 if fp8 else torch.float32,
            device=device,
        )
        self.pool_cache = torch.zeros(
            (num_blocks, *indexpool.pool_page_shape(block_size // self.ratio, fp8)),
            dtype=torch.int8 if fp8 else torch.bfloat16,
            device=device,
        )

    def _op_key(self, kind: str) -> str:
        verify_q_len = static_verify_q_len(get_current_vllm_config())
        plan = verify_window_plan(get_current_vllm_config())
        sc_share = sparse_core_select_share()
        pages = envs.TPU_HY4_INDEXPOOL_VERIFY_PAGES
        return (
            (
                f"pallas::hy_v4_flash_indexpool{kind}_t{self.theta:.6g}_e{self.eps:.3g}"
                f"_g{self.group_topk}_v{verify_q_len}_sc{sc_share}_p{plan_key(plan)}"
                + (f"_vp{pages}" if pages > 1 else "")
                + ("_sc1" if envs.TPU_HY4_INDEXPOOL_SC_SINGLE_BUFFER else "")
                + (
                    "_sv"
                    if envs.TPU_HY4_INDEXPOOL_SPLIT_VERIFY and kind == "_select"
                    else ""
                )
                + ("_fp8" if envs.TPU_HY4_INDEXPOOL_FP8 else "")
            )
            .replace(".", "p")
            .replace("+", "")
            .replace("-", "m")
        )

    def _op(self):
        # The full verify windows share selection blocks, and the SparseCores
        # select some prefill blocks (`select_groups`).
        verify_q_len = static_verify_q_len(get_current_vllm_config())
        plan = verify_window_plan(get_current_vllm_config())
        self._verify_q_len, self._plan = verify_q_len, plan
        sc_share = sparse_core_select_share()
        key = self._op_key("")
        op = _OPS.get(key)
        if op is not None:
            return op
        theta, eps, group_topk = self.theta, self.eps, self.group_topk
        verify_pages = max(1, envs.TPU_HY4_INDEXPOOL_VERIFY_PAGES)
        sc_single = envs.TPU_HY4_INDEXPOOL_SC_SINGLE_BUFFER

        def run(
            query: jax.Array,
            head_weights: jax.Array,
            token_keys: jax.Array,
            seq_lens: jax.Array,
            block_tables: jax.Array,
            query_start_loc: jax.Array,
            distribution: jax.Array,
            tail_cache: jax.Array,
            pool_cache: jax.Array,
            key_value: jax.Array,
            key_gate: jax.Array,
            ape: jax.Array,
            key_norm: jax.Array,
            indices: jax.Array,
        ) -> tuple[jax.Array, jax.Array, jax.Array]:
            meta = (seq_lens, block_tables, query_start_loc, distribution)
            tail_cache, pool_cache = indexpool.update_pool(
                tail_cache,
                pool_cache,
                token_keys,
                *meta,
                key_value,
                key_gate,
                ape,
                key_norm,
                indices,
                theta=theta,
                eps=eps,
            )
            words = indexpool.select_groups(
                query,
                head_weights,
                pool_cache,
                *meta,
                theta=theta,
                group_topk=group_topk,
                verify_q_len=program_verify_q_len(verify_q_len, plan, query.shape[0]),
                verify_pages=verify_pages,
                sparse_core_share=sc_share,
                sparse_core_single_buffer=sc_single,
            )
            return words, tail_cache, pool_cache

        op = pallas.jax_op(key, run, donate_argnums=(7, 8))

        def fake(
            query,
            head_weights,
            token_keys,
            seq_lens,
            block_tables,
            query_start_loc,
            distribution,
            tail_cache,
            pool_cache,
            *args,
        ):
            pages_per_seq = block_tables.shape[0] // seq_lens.shape[0]
            words = indexpool.mask_words(pages_per_seq * _pool_groups(pool_cache))
            return (
                torch.empty(
                    (query.shape[0], 1, words), dtype=torch.int32, device=query.device
                ),
                torch.empty_like(tail_cache),
                torch.empty_like(pool_cache),
            )

        op.register_fake(fake)
        _OPS[key] = op
        return op

    def _split_ops(self):
        """Sequence-parallel steps: the pool update (every rank) and the
        selection of this rank's rows (`seqpar.row_ranges`), as two ops; the
        selection reads the updated pool and donates nothing."""
        verify_q_len = static_verify_q_len(get_current_vllm_config())
        plan = verify_window_plan(get_current_vllm_config())
        sc_share = sparse_core_select_share()
        update_key, select_key = self._op_key("_update"), self._op_key("_select")
        update_op, select_op = _OPS.get(update_key), _OPS.get(select_key)
        if update_op is not None and select_op is not None:
            return update_op, select_op
        theta, eps, group_topk = self.theta, self.eps, self.group_topk
        verify_pages = max(1, envs.TPU_HY4_INDEXPOOL_VERIFY_PAGES)
        sc_single = envs.TPU_HY4_INDEXPOOL_SC_SINGLE_BUFFER
        split_verify = envs.TPU_HY4_INDEXPOOL_SPLIT_VERIFY > 0

        def update(
            token_keys: jax.Array,
            seq_lens: jax.Array,
            block_tables: jax.Array,
            query_start_loc: jax.Array,
            distribution: jax.Array,
            tail_cache: jax.Array,
            pool_cache: jax.Array,
            key_value: jax.Array,
            key_gate: jax.Array,
            ape: jax.Array,
            key_norm: jax.Array,
            indices: jax.Array,
        ) -> tuple[jax.Array, jax.Array]:
            return indexpool.update_pool(
                tail_cache,
                pool_cache,
                token_keys,
                seq_lens,
                block_tables,
                query_start_loc,
                distribution,
                key_value,
                key_gate,
                ape,
                key_norm,
                indices,
                theta=theta,
                eps=eps,
            )

        def select(
            query: jax.Array,
            head_weights: jax.Array,
            pool_cache: jax.Array,
            seq_lens: jax.Array,
            block_tables: jax.Array,
            query_start_loc: jax.Array,
            distribution: jax.Array,
            row_ranges: jax.Array,
        ) -> jax.Array:
            return indexpool.select_groups(
                query,
                head_weights,
                pool_cache,
                seq_lens,
                block_tables,
                query_start_loc,
                distribution,
                theta=theta,
                group_topk=group_topk,
                verify_q_len=program_verify_q_len(verify_q_len, plan, query.shape[0]),
                verify_pages=verify_pages,
                sparse_core_share=sc_share,
                sparse_core_single_buffer=sc_single,
                row_ranges=row_ranges,
                split_verify=split_verify,
            )

        update_op = pallas.jax_op(update_key, update, donate_argnums=(5, 6))
        update_op.register_fake(
            lambda *args: (torch.empty_like(args[5]), torch.empty_like(args[6]))
        )
        select_op = pallas.jax_op(select_key, select)

        def select_fake(query, head_weights, pool_cache, seq_lens, block_tables, *args):
            pages_per_seq = block_tables.shape[0] // seq_lens.shape[0]
            words = indexpool.mask_words(pages_per_seq * _pool_groups(pool_cache))
            return torch.empty(
                (query.shape[0], 1, words), dtype=torch.int32, device=query.device
            )

        select_op.register_fake(select_fake)
        _OPS[update_key], _OPS[select_key] = update_op, select_op
        return update_op, select_op

    def forward(
        self,
        hidden_states: torch.Tensor,
        q_c: torch.Tensor,
        attn_metadata: Any,
    ) -> torch.Tensor:
        num_tokens = hidden_states.shape[0]
        if attn_metadata is None or self.tail_cache is None:
            # Memory probe: the MLA layer returns before reading the mask.
            return torch.zeros(
                (num_tokens, 1, 128), dtype=torch.int32, device=hidden_states.device
            )
        if self.fused_projections:
            query, head_weights, keys = self._projections_op(
                q_c,
                hidden_states,
                self.query_projection.weight,
                self.head_weight_projection.weight,
                self.token_key_projection.weight,
                self.token_key_norm.weight,
            )
        else:
            query = self.query_projection(q_c)[0]
            head_weights = self.head_weight_projection(hidden_states)[0]
            keys = self.token_key_norm(self.token_key_projection(hidden_states)[0])
        query = query.view(num_tokens, self.num_heads, -1)
        # The layers' stacks of pooling weights (`param_bank.stacked_entries`).
        stacks, indices = stacked_entries(
            query.device,
            (self.key_value_projection, "weight"),
            (self.key_gate_projection, "weight"),
            (self, "intra_group_ape"),
            (self.key_norm, "weight"),
        )
        meta = (
            attn_metadata.seq_lens,
            attn_metadata.block_tables,
            attn_metadata.query_start_loc,
            attn_metadata.request_distribution,
        )
        if seqpar.active():
            tail, pool = self._update_op(
                keys.to(torch.bfloat16),
                *meta,
                self.tail_cache,
                self.pool_cache,
                *stacks,
                indices,
            )
            self.tail_cache.copy_(tail)
            self.pool_cache.copy_(pool)
            # Each rank selects its own rows where a prefill request scores
            # its groups (past `group_topk` groups), and the ranks gather
            # them; else every rank selects every row, which costs little.
            # Prefill requests follow the verify windows where this program
            # has them (as `select_groups` takes them), else the decodes.
            q_len = program_verify_q_len(self._verify_q_len, self._plan, num_tokens)
            distribution = attn_metadata.request_distribution
            seq_lens = attn_metadata.seq_lens
            slot = torch.arange(seq_lens.shape[0], device=seq_lens.device)
            prefill = (slot >= distribution[0 if q_len is None else 1]) & (
                slot < distribution[2]
            )
            scored = prefill & (seq_lens > indexpool.GROUP * self.group_topk)
            if envs.TPU_HY4_INDEXPOOL_SPLIT_VERIFY and q_len is not None:
                # Long verify windows split their selection as well.
                windows = (slot >= distribution[0]) & (slot < distribution[1])
                long_windows = seq_lens >= envs.TPU_HY4_INDEXPOOL_SPLIT_VERIFY
                scored = scored | (windows & long_windows)
            split = scored.any().to(torch.int32).reshape(1)
            # `0, T, 0, 0` (no tensor literal: the compiled graph lifts those
            # to inputs that it never passes).
            lane = torch.arange(4, dtype=torch.int32, device=seq_lens.device)
            every_row = (lane == 1).to(torch.int32) * num_tokens
            own = seqpar.row_ranges(num_tokens, query.device)
            words = self._split_select_op(
                query,
                head_weights,
                self.pool_cache,
                *meta,
                own * split + every_row * (1 - split),
            )
            words = seqpar.gather_selected_rows(words, split)
        else:
            words, tail, pool = self._indexpool_op(
                query,
                head_weights,
                keys.to(torch.bfloat16),
                *meta,
                self.tail_cache,
                self.pool_cache,
                *stacks,
                indices,
            )
            self.tail_cache.copy_(tail)
            self.pool_cache.copy_(pool)
        return words


class HyFlashAttention(nn.Module):
    """Gated MLA with a learnable sink, sandwich post-norm and per-type
    top-k selection (window or IndexPool).

    Without `indexer`, a DSA layer takes its selection from the caller
    (`forward`'s `words`), as the DFly draft layers do; a `draft` layer
    verifies the drafter's `1 + K` blocks, never the target's windows.
    """

    # `[rows, 1, W]` int32 buffer that keeps the selection of every token of
    # the last forward (`keep_selections`), or None.
    selection_snapshot: torch.Tensor | None
    # `[1]` int32 TP rank (`HyFlashMLA.kv_shards`), or None.
    kv_rank: torch.Tensor | None

    def __init__(
        self,
        vllm_config: VllmConfig,
        config: HYV4FlashTextConfig,
        layer_idx: int,
        quant_for: functools.partial | Any,
        prefix: str,
        indexer: bool = True,
        draft: bool = False,
    ) -> None:
        super().__init__()
        self.is_window = config.is_window_layer(layer_idx)
        prefix_attn = prefix
        tp = get_tensor_model_parallel_world_size()
        if self.is_window:
            heads = config.swa_num_attention_heads
            nope, rope = config.swa_qk_nope_head_dim, config.swa_qk_rope_head_dim
            v_dim = config.swa_v_head_dim
        else:
            heads = config.num_attention_heads
            nope, rope, v_dim = (
                config.qk_nope_head_dim,
                config.qk_rope_head_dim,
                config.v_head_dim,
            )
        if config.kv_lora_rank != 512 or rope != 64:
            raise ValueError("The TPU sparse MLA kernel needs latent 512 + RoPE 64")
        self.num_local_heads = heads // tp
        # A DSA layer whose cache the TP ranks split by token attends every
        # head on every rank (`HyFlashMLA.kv_shards`).
        shards = envs.TPU_HY4_DSA_KV_SHARDS if envs.TPU_HY4_DSA_KV_SHARDS > 1 else 0
        if shards and (shards != tp or not envs.TPU_HY4_WINDOW_KV):
            raise ValueError(
                "TPU_HY4_DSA_KV_SHARDS must be the TP size and needs TPU_HY4_WINDOW_KV"
            )
        self.kv_shards = 0 if self.is_window else shards
        attn_heads = heads if self.kv_shards else self.num_local_heads
        head_linear = ReplicatedLinear if self.kv_shards else ColumnParallelLinear
        self.nope, self.rope, self.v_dim = nope, rope, v_dim
        self.qk_head_dim = nope + rope
        self.q_lora_rank = config.q_lora_rank
        self.kv_lora_rank = config.kv_lora_rank
        self.window = config.sliding_window
        eps = config.rms_norm_eps
        hidden = config.hidden_size

        self.q_a_proj = ReplicatedLinear(
            hidden,
            self.q_lora_rank,
            bias=False,
            quant_config=quant_for(f"{prefix_attn}.q_a_proj"),
            prefix=f"{prefix_attn}.q_a_proj",
        )
        self.kv_a_proj_with_mqa = ReplicatedLinear(
            hidden,
            self.kv_lora_rank + rope,
            bias=False,
            quant_config=quant_for(f"{prefix_attn}.kv_a_proj_with_mqa"),
            prefix=f"{prefix_attn}.kv_a_proj_with_mqa",
        )
        self.q_a_layernorm = RMSNorm(self.q_lora_rank, eps)
        self.kv_a_layernorm = RMSNorm(self.kv_lora_rank, eps)
        self.q_b_proj = head_linear(
            self.q_lora_rank,
            heads * self.qk_head_dim,
            bias=False,
            quant_config=quant_for(f"{prefix_attn}.q_b_proj"),
            prefix=f"{prefix_attn}.q_b_proj",
        )
        self.kv_b_proj = head_linear(
            self.kv_lora_rank,
            heads * (nope + v_dim),
            bias=False,
            quant_config=quant_for(f"{prefix_attn}.kv_b_proj"),
            prefix=f"{prefix_attn}.kv_b_proj",
        )
        self.linear_gate = ColumnParallelLinear(
            hidden,
            heads * v_dim,
            bias=False,
            quant_config=quant_for(f"{prefix_attn}.linear_gate"),
            prefix=f"{prefix_attn}.linear_gate",
        )
        self.o_proj = RowParallelLinear(
            heads * v_dim,
            hidden,
            bias=False,
            quant_config=quant_for(f"{prefix_attn}.o_proj"),
            reduce_results=True,
            prefix=f"{prefix_attn}.o_proj",
        )
        self.post_proj_norm = RMSNorm(hidden, eps)
        self.learnable_sink_param = nn.Parameter(
            torch.zeros(attn_heads, dtype=torch.float32),
            requires_grad=False,
        )
        set_weight_attrs(self.learnable_sink_param, {"weight_loader": _load_sink})
        theta = config.rope_theta_for_layer(layer_idx)
        self.register_buffer(
            "inv_freq",
            theta ** (-torch.arange(0, rope, 2, dtype=torch.float32) / rope),
            persistent=False,
        )
        self.compressed_indexer = (
            None
            if self.is_window or not indexer
            else HyFlashIndexer(
                vllm_config, config, layer_idx, f"{prefix}.compressed_indexer"
            )
        )
        self.register_buffer("selection_snapshot", None, persistent=False)
        self.mla_attn = HyFlashMLA(
            num_heads=attn_heads,
            scale=self.qk_head_dim**-0.5,
            qk_nope_head_dim=nope,
            qk_rope_head_dim=rope,
            v_head_dim=v_dim,
            q_lora_rank=self.q_lora_rank,
            kv_lora_rank=self.kv_lora_rank,
            kv_b_proj=self.kv_b_proj,
            cache_config=vllm_config.cache_config,
            quant_config=None,
            prefix=f"{prefix}.attn",
            use_sparse=True,
        )
        self.mla_attn.window = self.window if self.is_window else None
        if self.is_window and not draft and envs.TPU_HY4_WINDOW_KV:
            self.mla_attn.kv_sliding_window = self.window
        self.mla_attn.draft = draft
        # `[1]` int32 TP rank of a DSA layer whose cache the ranks split.
        self.register_buffer("kv_rank", None, persistent=False)
        if shards:
            # Every layer's pages hold this rank's 1/n of a block
            # (`kv_token_shards`); the DSA layers attend over theirs.
            self.mla_attn.kv_token_shards = shards
            if not self.is_window:
                self.mla_attn.kv_shards = shards
                self.register_buffer(
                    "kv_rank",
                    torch.tensor([get_tensor_model_parallel_rank()], dtype=torch.int32),
                    persistent=False,
                )
        # One Pallas kernel runs the projections up to the MLA kernel's inputs
        # when they are bf16 (chips without an FP8 MXU); it reads the weights
        # in vLLM's [out, in] layout.
        absorbed_bf16 = not should_quantize_on_load(self.mla_attn.prefix)
        dense = (self.q_a_proj, self.kv_a_proj_with_mqa, self.q_b_proj)
        self.fused_prologue = absorbed_bf16 and keeps_unquantized_weights(*dense)
        if self.fused_prologue:
            for linear in dense:
                setattr(linear, KEEP_VLLM_LAYOUT_ATTR, True)
            # With every head on each rank (`kv_shards`), 512-token blocks of
            # the 32 heads' outputs don't fit VMEM next to the weights.
            self._prologue_op = _mla_prologue_op(eps, 128 if self.kv_shards else 512)
        # Likewise one kernel runs the output stage (W_UV, the sigmoid gate and
        # o_proj) up to the all-reduce.
        gated_output = (self.linear_gate, self.o_proj)
        self.fused_output = absorbed_bf16 and keeps_unquantized_weights(*gated_output)
        if self.fused_output:
            for linear in gated_output:
                setattr(linear, KEEP_VLLM_LAYOUT_ATTR, True)
            self._output_op = _mla_gated_output_op()

    @property
    def output_norm(self) -> RMSNorm:
        return self.post_proj_norm

    def _prologue(
        self, positions: torch.Tensor, hidden_states: torch.Tensor
    ) -> tuple[torch.Tensor, ...]:
        """The MLA kernel's inputs (`q_c` too, for the indexer) from the layer's
        linears and norms."""
        q_c = self.q_a_layernorm(self.q_a_proj(hidden_states)[0])
        kv = self.kv_a_proj_with_mqa(hidden_states)[0]
        kv_c = self.kv_a_layernorm(kv[:, : self.kv_lora_rank].contiguous())
        k_pe = rope_interleaved(
            kv[:, self.kv_lora_rank :], positions, self.inv_freq
        ).to(hidden_states.dtype)
        q = self.q_b_proj(q_c)[0].unflatten(1, (self.mla_attn.num_heads, -1))
        ql_nope = self.mla_attn.absorb(q[..., : self.nope])
        q_pe = rope_interleaved(q[..., self.nope :], positions, self.inv_freq).to(
            hidden_states.dtype
        )
        return q_c, ql_nope, q_pe, kv_c, k_pe

    def keep_selections(self, rows: int, width: int) -> None:
        """Keep each forward's `[T, 1, W]` selection in `selection_snapshot`
        (`[rows, 1, width]`, `rows >= T` and `width >= W`): row `t`, words
        `:W` hold token `t`'s groups."""
        assert self.compressed_indexer is not None, "only an IndexPool layer"
        self.register_buffer(
            "selection_snapshot",
            torch.zeros(
                (rows, 1, width), dtype=torch.int32, device=self.inv_freq.device
            ),
            persistent=False,
        )

    def _select(self, hidden_states: torch.Tensor, q_c: torch.Tensor) -> torch.Tensor:
        """The IndexPool's selection, kept in `selection_snapshot` if set."""
        assert self.compressed_indexer is not None
        attn_metadata, _, _, _ = get_attention_context(self.mla_attn.layer_name)
        words = self.compressed_indexer(hidden_states, q_c, attn_metadata)
        snapshot = self.selection_snapshot
        if snapshot is not None:
            snapshot[: words.shape[0], :, : words.shape[2]].copy_(words)
        return words

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        normalize: bool = True,
        words: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """The block output, after `post_proj_norm` unless not `normalize`.

        `words` is a DSA layer's `[T, 1, W]` selection when it has no
        IndexPool of its own."""
        if self.fused_prologue:
            stacks, indices = stacked_entries(
                hidden_states.device,
                (self, "inv_freq"),
                (self.q_a_layernorm, "weight"),
                (self.kv_a_layernorm, "weight"),
            )
            q_c, ql_nope, q_pe, kv_c, k_pe = self._prologue_op(
                hidden_states,
                positions,
                *stacks,
                self.kv_a_proj_with_mqa.weight,
                self.q_a_proj.weight,
                self.q_b_proj.weight,
                self.mla_attn.W_UK_T,
                indices,
            )
        else:
            q_c, ql_nope, q_pe, kv_c, k_pe = self._prologue(positions, hidden_states)
        if self.compressed_indexer is not None:
            assert words is None, "an IndexPool layer selects its own groups"
            words = self._select(hidden_states, q_c)
        assert (words is None) == self.is_window, "a DSA layer needs a selection"
        (sinks,), sink_col = stacked_entries(
            hidden_states.device, (self, "learnable_sink_param")
        )
        out = self.mla_attn.forward_with_sinks(
            ql_nope, q_pe, kv_c, k_pe, words, sinks, sink_col, self.kv_rank
        )
        if self.fused_output:
            out = self._fused_gated_output(out, hidden_states)
        else:
            out = self.mla_attn.up_project(out)
            gate = self.linear_gate(hidden_states)[0]
            out = (out.to(torch.float32) * torch.sigmoid(gate.to(torch.float32))).to(
                hidden_states.dtype
            )
            out = self.o_proj(out)[0]
            if self.o_proj.reduce_results and self.o_proj.tp_size > 1:
                out = seqpar.take(out)
        return self.post_proj_norm(out) if normalize else out

    def _fused_gated_output(
        self, out: torch.Tensor, hidden_states: torch.Tensor
    ) -> torch.Tensor:
        """`o_proj(up_project(out) * sigmoid(linear_gate(x)))` by the fused
        kernel, all-reduced if `o_proj` reduces: in the same kernel where the
        Pallas all-reduce's two-shot would reduce it, or, with split streams
        (`sequence_parallel`), reduce-scattered by the ring in the same kernel
        in steps large enough for that to pay."""
        weights = (self.mla_attn.out_w_uv, self.linear_gate.weight, self.o_proj.weight)
        if not (self.o_proj.reduce_results and self.o_proj.tp_size > 1):
            return self._output_op(out, hidden_states, *weights)
        if seqpar.active():
            reduced = seqpar.reduce_gated_output(out, hidden_states, *weights)
        else:
            reduced = gated_output_all_reduce(out, hidden_states, *weights)
        if reduced is not None:
            return reduced
        return seqpar.reduce(self._output_op(out, hidden_states, *weights))


def quant_or_none(
    quant_config: QuantizationConfig | None, skipped: frozenset[str], name: str
) -> QuantizationConfig | None:
    """`quant_config` unless the checkpoint left `name` unquantized."""
    if quant_config is None or name in skipped:
        return None
    return quant_config
