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
"""Small-batch MoE over FP8 experts without token permutation, for chips
without an FP8 MXU.

From each token's top-k expert ids and weights, one kernel finds this rank's
local experts that a live token routes to, DMAs each one's FP8 weights into
VMEM once, dequantizes them to bf16 there, runs every token through the
expert and adds the routed tokens' weighted outputs in f32:

    out[t] = sum over k with ids[t, k] local, live[t]:
             weights[t, k] * y(ids[t, k], x[t])
    y(e, x) = bf16(bf16(act(x @ w1[e] * s1[e])) @ w2[e] * s2[e])

`act` is SiLU-and-mul of the gate and up halves, optionally with the gate
clamped above and up clamped to +-limit. The roundings are the grouped-matmul
path's: f32 products, a bf16 activation and a bf16 expert output.

There is no sort, permutation or combine to do, and nothing is written to
HBM but the result. Each token goes through every active expert, so the
matmul work grows with the token count; it is meant for decode-sized steps,
where the expert weights' DMAs dominate. `kernels/experimental/
moe_dense_expert.py` is the same idea for chips with an FP8 MXU, which
quantizes the activations instead.
"""

from __future__ import annotations

import functools

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

_LANES = 128
_SUBLANES = 8
_DMAS_PER_EXPERT = 4


def _block_cols(*dims: int) -> int:
    """The widest of 512, 256 and 128 columns that divides every dim."""
    for cols in (512, 256, _LANES):
        if all(d % cols == 0 for d in dims):
            return cols
    raise NotImplementedError(f"MoE dims {dims} must be multiples of {_LANES}")


def _act(gate: jax.Array, up: jax.Array, limit: float | None) -> jax.Array:
    if limit is not None:
        gate = jnp.minimum(gate, limit)
        up = jnp.clip(up, -limit, limit)
    return jax.nn.silu(gate) * up


def _kernel(
    ids_s,
    live_s,
    start_s,
    x_ref,
    ids_ref,
    w_ref,
    live_ref,
    w1_hbm,
    w2_hbm,
    s1_hbm,
    s2_hbm,
    out_ref,
    w1_buf,
    w2_buf,
    s1_buf,
    s2_buf,
    coeff_ref,
    a_ref,
    acc_ref,
    active_ref,
    order_ref,
    sem,
    *,
    tokens,
    topk,
    hidden,
    inter,
    experts,
    slots,
    cols,
    limit,
):
    start = start_s[0]

    # Mark the local experts a live token routes to. `active_ref[experts]`
    # takes the routes that are not this rank's, so the loop does not branch.
    def clear(e, carry):
        active_ref[e] = 0
        return carry

    lax.fori_loop(0, experts + 1, clear, 0)

    def mark(t, carry):
        live = live_s[t] != 0
        for j in range(topk):
            local = ids_s[t * topk + j] - start
            inside = live & (local >= 0) & (local < experts)
            active_ref[jnp.where(inside, local, experts)] = 1
        return carry

    lax.fori_loop(0, tokens, mark, 0)

    def compact(e, count):
        @pl.when(active_ref[e] != 0)
        def _():
            order_ref[count] = e

        return count + active_ref[e]

    count = lax.fori_loop(0, experts, compact, jnp.int32(0))

    # coeff[t, e]: token t's routing weight on local expert e, 0 if none.
    local_ids = ids_ref[...] - start
    weights = jnp.where(live_ref[...] != 0, w_ref[...], 0.0)
    column = lax.broadcasted_iota(jnp.int32, coeff_ref.shape, 1)
    coeff = jnp.zeros(coeff_ref.shape, jnp.float32)
    for j in range(topk):
        coeff += jnp.where(column == local_ids[:, j : j + 1], weights[:, j : j + 1], 0)
    coeff_ref[...] = coeff
    acc_ref[...] = jnp.zeros(acc_ref.shape, jnp.float32)

    def copies(step):
        e = order_ref[step]
        slot = lax.rem(step, slots)
        return [
            pltpu.make_async_copy(w1_hbm.at[e], w1_buf.at[slot], sem.at[slot, 0]),
            pltpu.make_async_copy(w2_hbm.at[e], w2_buf.at[slot], sem.at[slot, 1]),
            pltpu.make_async_copy(s1_hbm.at[e, 0], s1_buf.at[slot], sem.at[slot, 2]),
            pltpu.make_async_copy(s2_hbm.at[e, 0], s2_buf.at[slot], sem.at[slot, 3]),
        ]

    def compute(step):
        e = order_ref[step]
        slot = lax.rem(step, slots)
        w1, w2 = w1_buf.at[slot], w2_buf.at[slot]
        s1, s2 = s1_buf.at[slot], s2_buf.at[slot]
        c = jnp.sum(jnp.where(column == e, coeff_ref[...], 0), axis=1, keepdims=True)
        x = x_ref[...]
        for n in range(0, inter, cols):
            gate = jnp.dot(
                x,
                w1[:, n : n + cols],
                preferred_element_type=jnp.float32,
            )
            up = jnp.dot(
                x,
                w1[:, inter + n : inter + n + cols],
                preferred_element_type=jnp.float32,
            )
            gate = gate * s1[:, n : n + cols]
            up = up * s1[:, inter + n : inter + n + cols]
            a_ref[:, n : n + cols] = _act(gate, up, limit).astype(jnp.bfloat16)
        a = a_ref[...]
        for n in range(0, hidden, cols):
            y = jnp.dot(
                a,
                w2[:, n : n + cols],
                preferred_element_type=jnp.float32,
            )
            y = (y * s2[:, n : n + cols]).astype(jnp.bfloat16).astype(jnp.float32)
            # A token that does not route here may have a non-finite output
            # (padding rows hold anything): select rather than multiply by 0.
            acc_ref[:, n : n + cols] += jnp.where(c != 0, y * c, 0)

    @pl.when(count > 0)
    def _():
        for first in range(slots - 1):

            @pl.when(first < count)
            def _(first=first):
                for copy in copies(jnp.int32(first)):
                    copy.start()

        def body(step, carry):
            if slots == 1:
                for copy in copies(step):
                    copy.start()
            for copy in copies(step):
                copy.wait()
            if slots > 1:

                @pl.when(step + slots - 1 < count)
                def _():
                    for copy in copies(step + slots - 1):
                        copy.start()

            compute(step)
            return carry

        lax.fori_loop(0, count, body, 0)

    out_ref[...] = acc_ref[...].astype(out_ref.dtype)


@functools.partial(jax.jit, static_argnames=("swiglu_limit", "slots", "interpret"))
def dense_expert_moe_w8(
    x: jax.Array,
    topk_ids: jax.Array,
    topk_weights: jax.Array,
    live: jax.Array,
    experts_start: jax.Array,
    w1: jax.Array,
    w2: jax.Array,
    s1: jax.Array,
    s2: jax.Array,
    *,
    swiglu_limit: float | None = None,
    slots: int = 3,
    interpret: bool = False,
) -> jax.Array:
    """This rank's routed-expert sum `[T, H]` bf16, before any all-reduce.

    Args:
      x: `[T, H]` bf16 tokens, `T` a multiple of 8.
      topk_ids: `[T, K]` int32 global expert ids.
      topk_weights: `[T, K]` f32 routing weights.
      live: `[T]` int32, 0 for a padding token (it routes nowhere).
      experts_start: `[1]` int32, the first global id of this rank's experts.
      w1: `[E, H, 2I]` FP8, the gate then the up projection, input-major.
      w2: `[E, I, H]` FP8.
      s1: `[E, 1, 1, 2I]` f32 per-output-channel scales of `w1`.
      s2: `[E, 1, 1, H]` f32 per-output-channel scales of `w2`.
      swiglu_limit: clamp the gate above and up to +-limit, or None.
      slots: expert weight buffers, so up to `slots - 1` experts' DMAs run
        ahead of the one computing.
    """
    tokens, hidden = x.shape
    topk = topk_ids.shape[1]
    experts, inter, _ = w2.shape
    if tokens % _SUBLANES:
        raise NotImplementedError(f"token count {tokens} is not a multiple of 8")
    if w1.shape != (experts, hidden, 2 * inter) or w2.shape[2] != hidden:
        raise NotImplementedError(
            f"expert weights {w1.shape} and {w2.shape} do not match {x.shape}"
        )
    if s1.shape != (experts, 1, 1, 2 * inter) or s2.shape != (experts, 1, 1, hidden):
        raise NotImplementedError(
            f"scales {s1.shape} and {s2.shape} are not per output channel"
        )
    assert x.dtype == jnp.bfloat16, x.dtype
    assert topk_ids.shape == topk_weights.shape == (tokens, topk)
    assert live.shape == (tokens,) and experts_start.shape == (1,)
    assert slots >= 1
    cols = _block_cols(hidden, inter)
    padded_experts = pl.cdiv(experts, _LANES) * _LANES

    vmem = pl.BlockSpec(memory_space=pltpu.VMEM)
    hbm = pl.BlockSpec(memory_space=pltpu.HBM)
    kernel = functools.partial(
        _kernel,
        tokens=tokens,
        topk=topk,
        hidden=hidden,
        inter=inter,
        experts=experts,
        slots=slots,
        cols=cols,
        limit=swiglu_limit,
    )
    vmem_limit = None
    if not interpret:
        vmem_limit = pltpu.get_tpu_info().vmem_capacity_bytes * 3 // 4
    return pl.pallas_call(
        kernel,
        out_shape=jax.ShapeDtypeStruct((tokens, hidden), x.dtype),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=3,
            grid=(1,),
            in_specs=[vmem] * 4 + [hbm] * 4,
            out_specs=vmem,
            scratch_shapes=[
                pltpu.VMEM((slots, hidden, 2 * inter), w1.dtype),
                pltpu.VMEM((slots, inter, hidden), w2.dtype),
                pltpu.VMEM((slots, 1, 2 * inter), jnp.float32),
                pltpu.VMEM((slots, 1, hidden), jnp.float32),
                pltpu.VMEM((tokens, padded_experts), jnp.float32),
                pltpu.VMEM((tokens, inter), jnp.bfloat16),
                pltpu.VMEM((tokens, hidden), jnp.float32),
                pltpu.SMEM((experts + 1,), jnp.int32),
                pltpu.SMEM((experts,), jnp.int32),
                pltpu.SemaphoreType.DMA((slots, _DMAS_PER_EXPERT)),
            ],
        ),
        compiler_params=pltpu.CompilerParams(vmem_limit_bytes=vmem_limit),
        interpret=pltpu.InterpretParams() if interpret else False,
        name=f"dense_expert_moe_w8_t{tokens}_e{experts}",
    )(
        topk_ids.reshape(-1),
        live,
        experts_start,
        x,
        topk_ids,
        topk_weights.astype(jnp.float32),
        live.reshape(tokens, 1),
        w1,
        w2,
        s1.astype(jnp.float32),
        s2.astype(jnp.float32),
    )
