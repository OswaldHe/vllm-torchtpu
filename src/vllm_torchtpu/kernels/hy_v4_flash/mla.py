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
"""Hy4-Flash MLA attention on the TensorCore: paged, masked, with sinks.

Each query token attends to a subset of its causal KV positions in the
paged sparse-MLA caches (layout in `kernels/mla/masked_dense/kernel.py`):

- sliding-window layers: the last `window` positions, from the positions;
- DSA layers: the 4-token groups IndexPool selected plus the token's own
  group, as one bit per group in `mask_words` (`[T, 1, W]` int32: bit `b` of
  word `w` is group `32 * w + b`, i.e. KV positions `128 * w + 4 * b + 0..3`).

The kernel streams the KV blocks covering each query block straight from the
cache pages (no gather) and runs an online softmax. Each head's learnable
sink logit `s` joins the softmax denominator, so the output is
`acc / (l + exp(s - m))`. Queries and outputs are latent (absorbed) MLA:
`q_nope [T, H, 512]`, `q_pe [T, H, 64]`, output `[T, H, 512]`.

The work runs as two calls: the decode requests (one query each) and the
rest, each a grid over requests with a double-buffered DMA pipeline that
crosses request boundaries.
"""

from __future__ import annotations

import functools

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

MASK_VALUE = -0.7 * float(jnp.finfo(jnp.float32).max)
LATENT = 512
ROPE = 64
ROPE_LANES = 128
GROUP = 4
TOKENS_PER_WORD = 32 * GROUP
DEFAULT_VMEM_LIMIT_BYTES = 96 * 1024 * 1024

# Scalar state slots (SMEM scratch).
_KV_SLOT, _Q_SLOT, _O_Q0, _O_NQ = 0, 1, 2, 4


def _cdiv(a, b):
    return (a + b - 1) // b


def _kernel(
    # Scalar prefetch.
    seq_lens_ref,  # [S]
    block_tables_ref,  # [S * pages_per_seq]
    cu_q_ref,  # [S + 1]
    segment_ref,  # [2]: first, end request of this call
    # Inputs.
    q_nope_hbm,  # [T, H, 512] bf16
    q_pe_hbm,  # [T, H, 128] bf16
    nope_hbm,  # [P, ps, 4, 128] u8
    rope_hbm,  # [P, ps // 4, 4, 128] u8
    words_hbm,  # [T, 1, W] i32 (DSA) or [1, 1, 128] (unused)
    sink_ref,  # [bq * H, 128] f32 (VMEM)
    out_init_hbm,  # [T, H, 512] bf16, aliased to the output
    # Output.
    out_hbm,
    # Scratch.
    qn_buf,  # [2, bq, H, 512] bf16
    qp_buf,  # [2, bq, H, 128] bf16
    w_buf,  # [2, bq, 1, W] i32
    kvn_buf,  # [2, bkv, 4, 128] u8
    kvr_buf,  # [2, bkv // 4, 4, 128] u8
    o_buf,  # [2, bq, H, 512] bf16
    sems,  # DMA [6, 2]
    state,  # SMEM i32[8]
    m_ref,  # [bq * H, 128] f32
    l_ref,  # [bq * H, 128] f32
    acc_ref,  # [bq * H, 512] f32
    *,
    bq: int,
    bkv: int,
    window: int | None,
    sm_scale: float,
    k_scale: float,
    use_words: bool,
):
    del out_init_hbm
    num_pages, page_size = nope_hbm.shape[:2]
    num_seqs = seq_lens_ref.shape[0]
    pages_per_seq = block_tables_ref.shape[0] // num_seqs
    heads = q_nope_hbm.shape[1]
    rows = bq * heads
    width = w_buf.shape[-1]
    nope_flat = nope_hbm.reshape(num_pages * page_size, 4, 128)
    rope_flat = rope_hbm.reshape(num_pages * page_size // GROUP, 4, 128)

    first, end = segment_ref[0], segment_ref[1]
    seq = first + pl.program_id(0)

    def info(s, b):
        q_start, q_end = cu_q_ref[s], cu_q_ref[s + 1]
        q_len = q_end - q_start
        q0 = q_start + b * bq
        nq = jnp.minimum(bq, q_end - q0)
        kv_len = seq_lens_ref[s]
        p0 = kv_len - q_len + b * bq
        lo = 0 if window is None else jnp.maximum(p0 - window + 1, 0)
        j_lo = lo // bkv
        j_hi = (p0 + nq - 1) // bkv + 1
        return q0, nq, p0, kv_len, j_lo, j_hi

    def num_blocks(s):
        return _cdiv(cu_q_ref[s + 1] - cu_q_ref[s], bq)

    def copy(src, dst, sem):
        return pltpu.make_async_copy(src, dst, sem)

    def kv_copies(s, j, slot):
        start = j * bkv
        page = block_tables_ref[s * pages_per_seq + start // page_size]
        row = page * page_size + start % page_size
        return (
            copy(nope_flat.at[pl.ds(row, bkv)], kvn_buf.at[slot], sems.at[0, slot]),
            copy(
                rope_flat.at[pl.ds(row // GROUP, bkv // GROUP)],
                kvr_buf.at[slot],
                sems.at[1, slot],
            ),
        )

    def kv_waits(slot):
        return (
            copy(kvn_buf.at[slot], kvn_buf.at[slot], sems.at[0, slot]),
            copy(kvr_buf.at[slot], kvr_buf.at[slot], sems.at[1, slot]),
        )

    def q_copies(q0, nq, slot):
        cps = [
            copy(
                q_nope_hbm.at[pl.ds(q0, nq)],
                qn_buf.at[slot, pl.ds(0, nq)],
                sems.at[2, slot],
            ),
            copy(
                q_pe_hbm.at[pl.ds(q0, nq)],
                qp_buf.at[slot, pl.ds(0, nq)],
                sems.at[3, slot],
            ),
        ]
        if use_words:
            cps.append(
                copy(
                    words_hbm.at[pl.ds(q0, nq)],
                    w_buf.at[slot, pl.ds(0, nq)],
                    sems.at[4, slot],
                )
            )
        return cps

    def start_block(s, b, q_slot, kv_slot):
        q0, nq, _, _, j_lo, _ = info(s, b)
        for cp in q_copies(q0, nq, q_slot):
            cp.start()
        for cp in kv_copies(s, j_lo, kv_slot):
            cp.start()

    def out_copy(q0, nq, slot):
        return copy(
            o_buf.at[slot, pl.ds(0, nq)], out_hbm.at[pl.ds(q0, nq)], sems.at[5, slot]
        )

    def wait_out(slot):
        nq = state[_O_NQ + slot]

        @pl.when(nq > 0)
        def _():
            out_copy(state[_O_Q0 + slot], nq, slot).wait()
            state[_O_NQ + slot] = 0

    def load_rows(buf, slot, lanes):
        """`[bq, H, lanes]` bf16 VMEM block as `[bq * H, lanes]` rows."""
        packed = buf.bitcast(jnp.uint32).at[slot].reshape(rows // 2, lanes)
        return pltpu.bitcast(packed[...], jnp.bfloat16)

    @pl.when(seq < end)
    def _():
        @pl.when(seq == first)
        def _():
            state[_KV_SLOT] = 0
            state[_Q_SLOT] = 0
            state[_O_NQ] = 0
            state[_O_NQ + 1] = 0
            start_block(seq, 0, 0, 0)

        def q_block(b, carry):
            q0, nq, p0, kv_len, j_lo, j_hi = info(seq, b)
            q_slot = state[_Q_SLOT]
            for cp in q_copies(q0, nq, q_slot):
                cp.wait()
            m_ref[...] = jnp.full_like(m_ref, MASK_VALUE)
            l_ref[...] = jnp.zeros_like(l_ref)
            acc_ref[...] = jnp.zeros_like(acc_ref)
            q_nope = load_rows(qn_buf, q_slot, LATENT)
            q_pe = load_rows(qp_buf, q_slot, ROPE_LANES)
            if use_words:
                words = w_buf[q_slot, :, 0, :]  # [bq, W]
            token = lax.broadcasted_iota(jnp.int32, (bq, bkv), 0)
            position = p0 + token

            def kv_block(j, carry):
                slot = state[_KV_SLOT]
                last = j + 1 == j_hi

                @pl.when(jnp.logical_not(last))
                def _():
                    for cp in kv_copies(seq, j + 1, 1 - slot):
                        cp.start()

                @pl.when(last & (b + 1 < num_blocks(seq)))
                def _():
                    start_block(seq, b + 1, 1 - q_slot, 1 - slot)

                @pl.when(last & (b + 1 == num_blocks(seq)) & (seq + 1 < end))
                def _():
                    start_block(seq + 1, 0, 1 - q_slot, 1 - slot)

                for cp in kv_waits(slot):
                    cp.wait()

                key = j * bkv + lax.broadcasted_iota(jnp.int32, (bkv, 1), 0)
                live = key < kv_len
                nope = kvn_buf[slot].reshape(bkv, LATENT)
                nope = pltpu.bitcast(nope, jnp.float8_e4m3fn).astype(jnp.bfloat16)
                nope = jnp.where(live, nope, 0)
                rope = kvr_buf[slot].reshape(bkv, ROPE_LANES)
                rope = pltpu.bitcast(rope, jnp.float8_e4m3fn).astype(jnp.bfloat16)
                lane = lax.broadcasted_iota(jnp.int32, (bkv, ROPE_LANES), 1)
                rope = jnp.where(live & (lane < ROPE), rope, 0)

                s = jnp.einsum(
                    "nd,md->nm", q_nope, nope, preferred_element_type=jnp.float32
                )
                s += jnp.einsum(
                    "nd,md->nm", q_pe, rope, preferred_element_type=jnp.float32
                )
                s *= sm_scale * k_scale

                key_row = j * bkv + lax.broadcasted_iota(jnp.int32, (bq, bkv), 1)
                mask = key_row <= position
                if window is not None:
                    mask &= key_row > position - window
                if use_words:
                    chunks = []
                    word_lane = lax.broadcasted_iota(jnp.int32, (bq, width), 1)
                    shift = lax.broadcasted_iota(jnp.int32, (bq, 128), 1) // GROUP
                    for c in range(bkv // TOKENS_PER_WORD):
                        index = j * (bkv // TOKENS_PER_WORD) + c
                        col = jnp.max(
                            jnp.where(
                                word_lane == index, words, jnp.iinfo(jnp.int32).min
                            ),
                            axis=1,
                            keepdims=True,
                        )
                        chunks.append(((col >> shift) & 1) == 1)
                    mask &= jnp.concatenate(chunks, axis=1)
                s = jnp.where(mask[:, None, :], s.reshape(bq, heads, bkv), MASK_VALUE)
                s = s.reshape(rows, bkv)

                m_prev = m_ref[:, :1]
                m_new = jnp.maximum(m_prev, jnp.max(s, axis=1, keepdims=True))
                p = jnp.where(s == MASK_VALUE, 0.0, jnp.exp(s - m_new))
                alpha = jnp.exp(m_prev - m_new)
                l_ref[...] = jnp.broadcast_to(
                    alpha * l_ref[:, :1] + jnp.sum(p, axis=1, keepdims=True),
                    l_ref.shape,
                )
                m_ref[...] = jnp.broadcast_to(m_new, m_ref.shape)
                pv = jnp.einsum(
                    "nm,md->nd",
                    p.astype(jnp.bfloat16),
                    nope,
                    preferred_element_type=jnp.float32,
                )
                if k_scale != 1.0:
                    pv *= k_scale
                acc_ref[...] = alpha * acc_ref[...] + pv
                state[_KV_SLOT] = 1 - slot
                return carry

            lax.fori_loop(j_lo, j_hi, kv_block, None)

            sink = sink_ref[:, :1]
            m = m_ref[:, :1]
            out = acc_ref[...] / (l_ref[:, :1] + jnp.exp(sink - m))
            wait_out(q_slot)
            o_buf.bitcast(jnp.uint32).at[q_slot].reshape(rows // 2, LATENT)[...] = (
                pltpu.bitcast(out.astype(jnp.bfloat16), jnp.uint32)
            )
            out_copy(q0, nq, q_slot).start()
            state[_O_Q0 + q_slot] = q0
            state[_O_NQ + q_slot] = nq
            state[_Q_SLOT] = 1 - q_slot
            return carry

        lax.fori_loop(0, num_blocks(seq), q_block, None)

        @pl.when(seq + 1 == end)
        def _():
            wait_out(0)
            wait_out(1)


def _call(
    q_nope,
    q_pe,
    cache_nope,
    cache_rope,
    words,
    sinks,
    out,
    seq_lens,
    block_tables,
    cu_q,
    segment,
    *,
    bq: int,
    bkv: int,
    window: int | None,
    sm_scale: float,
    k_scale: float,
    vmem_limit_bytes: int,
):
    _, heads, _ = q_nope.shape
    page_size = cache_nope.shape[1]
    if page_size % bkv or bkv % TOKENS_PER_WORD:
        raise ValueError(
            f"bkv {bkv} must divide the page ({page_size}) and be a multiple of 128"
        )
    if heads % 2:
        raise ValueError("the head count must be even")
    use_words = window is None
    rows = bq * heads
    sink_rows = jnp.broadcast_to(
        jnp.tile(sinks.astype(jnp.float32), bq)[:, None], (rows, 128)
    )
    width = words.shape[-1]
    hbm = pl.BlockSpec(memory_space=pltpu.HBM)
    vmem = pl.BlockSpec(memory_space=pltpu.VMEM)
    kernel = functools.partial(
        _kernel,
        bq=bq,
        bkv=bkv,
        window=window,
        sm_scale=sm_scale,
        k_scale=k_scale,
        use_words=use_words,
    )
    name = f"hy4_flash_mla-{'swa' if window else 'dsa'}-bq{bq}-bkv{bkv}-h{heads}"
    return pl.pallas_call(
        kernel,
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=4,
            grid=(seq_lens.shape[0],),
            in_specs=[hbm, hbm, hbm, hbm, hbm, vmem, hbm],
            out_specs=hbm,
            scratch_shapes=[
                pltpu.VMEM((2, bq, heads, LATENT), jnp.bfloat16),
                pltpu.VMEM((2, bq, heads, ROPE_LANES), jnp.bfloat16),
                pltpu.VMEM((2, bq, 1, width if use_words else 128), jnp.int32),
                pltpu.VMEM((2, bkv, 4, 128), jnp.uint8),
                pltpu.VMEM((2, bkv // GROUP, 4, 128), jnp.uint8),
                pltpu.VMEM((2, bq, heads, LATENT), jnp.bfloat16),
                pltpu.SemaphoreType.DMA((6, 2)),
                pltpu.SMEM((8,), jnp.int32),
                pltpu.VMEM((rows, 128), jnp.float32),
                pltpu.VMEM((rows, 128), jnp.float32),
                pltpu.VMEM((rows, LATENT), jnp.float32),
            ],
        ),
        out_shape=jax.ShapeDtypeStruct(out.shape, out.dtype),
        input_output_aliases={10: 0},
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("arbitrary",),
            vmem_limit_bytes=vmem_limit_bytes,
        ),
        name=name,
    )(
        seq_lens,
        block_tables,
        cu_q,
        segment,
        q_nope,
        q_pe,
        cache_nope,
        cache_rope,
        words,
        sink_rows,
        out,
    )


def hy4_flash_mla(
    q_nope: jax.Array,
    q_pe: jax.Array,
    cache_nope: jax.Array,
    cache_rope: jax.Array,
    seq_lens: jax.Array,
    block_tables: jax.Array,
    query_start_loc: jax.Array,
    distribution: jax.Array,
    sinks: jax.Array,
    mask_words: jax.Array | None,
    *,
    window: int | None,
    sm_scale: float,
    k_scale: float = 1.0,
    prefill_bq: int = 128,
    decode_bkv: int = 256,
    prefill_bkv: int = 512,
    vmem_limit_bytes: int = DEFAULT_VMEM_LIMIT_BYTES,
) -> jax.Array:
    """Latent MLA attention with sinks over the paged caches.

    Args:
        q_nope: `[T, H, 512]` bf16 absorbed queries.
        q_pe: `[T, H, 64]` bf16 RoPE queries.
        cache_nope: `u8[pages, page_size, 4, 128]`, this step's keys written.
        cache_rope: `u8[pages, page_size // 4, 4, 128]`.
        seq_lens: `[S]` KV lengths including this step's tokens.
        block_tables: `[S * pages_per_seq]` page table.
        query_start_loc: `[S + 1]`.
        distribution: `[3]` (decode end, prefill end, request count); requests
            before the decode end have one query each.
        sinks: `[H]` f32 sink logits.
        mask_words: `[T, 1, W]` int32 group bits (DSA), or None with `window`.
        window: Sliding window, or None for DSA.
        sm_scale: Softmax scale.
        k_scale: FP8 cache scale.
        prefill_bq: Query tokens per block outside the decode call.
        decode_bkv, prefill_bkv: KV tokens per streamed block.

    Returns:
        `[T, H, 512]` bf16; rows past the scheduled tokens are zero.
    """
    if (window is None) == (mask_words is None):
        raise ValueError("give exactly one of window and mask_words")
    q_pe = jnp.pad(q_pe, ((0, 0), (0, 0), (0, ROPE_LANES - q_pe.shape[-1])))
    words = mask_words if mask_words is not None else jnp.zeros((1, 1, 128), jnp.int32)
    out = jnp.zeros(q_nope.shape, jnp.bfloat16)
    decode_end = distribution[0]
    common = dict(
        window=window,
        sm_scale=sm_scale,
        k_scale=k_scale,
        vmem_limit_bytes=vmem_limit_bytes,
    )
    args = (q_nope, q_pe, cache_nope, cache_rope, words, sinks)
    meta = (seq_lens, block_tables, query_start_loc)
    out = _call(
        *args,
        out,
        *meta,
        jnp.stack([jnp.int32(0), decode_end]).astype(jnp.int32),
        bq=1,
        bkv=decode_bkv,
        **common,
    )
    return _call(
        *args,
        out,
        *meta,
        jnp.stack([decode_end, distribution[2]]).astype(jnp.int32),
        bq=prefill_bq,
        bkv=prefill_bkv,
        **common,
    )
