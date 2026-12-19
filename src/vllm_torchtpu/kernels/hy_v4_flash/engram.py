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
"""Hy4-Flash Engram's device side in two TensorCore kernels, around the TP
all-reduce of the projection.

`engram_project` turns the table rows a runner hook gathered for this
chip's hash heads into its share of the keys and value:

    rows_h = bf16(rms(rows_h) * lookup_norm[h])          per head
    proj   = bf16(rows @ W + bias)                       [T, (hc + 1) * d]

`W` comes as `[in, out]`, whose minor dimension is the projection's width:
in `[out, in]` it would be this chip's heads (192 lanes on 8 chips), which
XLA stores column-major and copies into rows before every call.

`engram_update` adds the previous block's output to the residual streams
(optional, as the iHC kernel does) and applies the gated update to each
stream `i` from the all-reduced projection (key `i`, value `hc`):

    key_i = bf16(rms(proj_i) * key_norm[i]),  q_i = bf16(rms(h_i) * query_norm[i])
    dot_i = bf16(bf16(sum(bf16(key_i * q_i))) * d^-0.5)
    gate_i = bf16(sigmoid(sign(dot_i) * bf16(sqrt(max(|dot_i|, 1e-6)))))
    h_i   = bf16(h_i + bf16((gate_i + hc_scale[i]) * gamma * rms(value)) * live)

RMS norms are in f32 with the model's epsilon; the bf16 roundings are the
PyTorch path's.
"""

from __future__ import annotations

import functools

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.kernels.hy_v4_flash import scoped_vmem_limit

_NN = (((1,), (0,)), ((), ()))  # x [m, k] . w [k, n]
_BLOCK_TOKENS = 64


def _rms(x, eps):
    return x * lax.rsqrt(jnp.mean(x * x, axis=-1, keepdims=True) + eps)


def _bf16(x):
    return x.astype(jnp.bfloat16).astype(jnp.float32)


def _project_kernel(rows_ref, norm_ref, w_ref, bias_ref, out_ref, *, eps, head_dim):
    rows = rows_ref[...].astype(jnp.float32)  # [bt, heads * head_dim]
    width = rows.shape[1]
    # Each head's RMS over its own lanes, with full-width masks (a head is not
    # lane-aligned).
    head = lax.broadcasted_iota(jnp.int32, (1, width), 1) // head_dim
    squares = rows * rows
    inv_rms = jnp.zeros_like(rows)
    for h in range(width // head_dim):
        lanes = head == h
        mean = jnp.sum(jnp.where(lanes, squares, 0.0), axis=1, keepdims=True)
        inv_rms = jnp.where(lanes, lax.rsqrt(mean / head_dim + eps), inv_rms)
    normed = rows * inv_rms * norm_ref[...].astype(jnp.float32)
    proj = lax.dot_general(
        normed.astype(jnp.bfloat16), w_ref[...], _NN, preferred_element_type=jnp.float32
    )
    out_ref[...] = (proj + bias_ref[...].astype(jnp.float32)).astype(out_ref.dtype)


@functools.partial(jax.jit, static_argnames=("eps", "block_tokens", "interpret"))
def engram_project(
    rows: jax.Array,
    lookup_norm: jax.Array,
    weight: jax.Array,
    bias: jax.Array,
    *,
    eps: float,
    block_tokens: int = _BLOCK_TOKENS,
    interpret: bool = False,
) -> jax.Array:
    """This chip's share of the Engram keys and value.

    Args:
        rows: `[T, heads * head_dim]` bf16 gathered table rows.
        lookup_norm: `[heads, head_dim]` per-head RMSNorm weights.
        weight: `[heads * head_dim, (hc + 1) * d]` bf16 projection (`[in, out]`).
        bias: `[(hc + 1) * d]` bf16 (zero on all but one chip).
        interpret: Run the Pallas interpreter (CPU tests).

    Returns:
        `[T, (hc + 1) * d]` bf16, before the all-reduce over the chips.
    """
    num_tokens, width = rows.shape
    out_width = weight.shape[1]
    heads, head_dim = lookup_norm.shape
    assert heads * head_dim == width, (lookup_norm.shape, width)
    assert weight.shape == (width, out_width), weight.shape
    assert bias.shape == (out_width,), bias.shape
    block = min(block_tokens, num_tokens)
    vmem = pl.BlockSpec(memory_space=pltpu.VMEM)
    return pl.pallas_call(
        functools.partial(_project_kernel, eps=eps, head_dim=head_dim),
        grid=(pl.cdiv(num_tokens, block),),
        in_specs=[pl.BlockSpec((block, width), lambda i: (i, 0)), vmem, vmem, vmem],
        out_specs=pl.BlockSpec((block, out_width), lambda i: (i, 0)),
        out_shape=jax.ShapeDtypeStruct((num_tokens, out_width), rows.dtype),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("arbitrary",),
            vmem_limit_bytes=scoped_vmem_limit(interpret=interpret),
        ),
        interpret=interpret,
        name="hy4_flash_engram_project",
    )(rows, lookup_norm.reshape(1, width), weight, bias.reshape(1, out_width))


def _update_kernel(*refs, hc, eps, add, out_norm, out_norm_eps):
    refs = list(refs)
    h_ref = refs.pop(0)
    out_ref = post_ref = out_w_ref = None
    if add:
        out_ref, post_ref = refs.pop(0), refs.pop(0)
        if out_norm:
            out_w_ref = refs.pop(0)
    proj_ref, live_ref, key_w, query_w, scale_w, gamma_ref, h_out_ref = refs
    dim = gamma_ref.shape[1]
    out = post = None
    if out_ref is not None and post_ref is not None:
        out = out_ref[...].astype(jnp.float32)
        if out_w_ref is not None:
            out = _bf16(_rms(out, out_norm_eps) * out_w_ref[...].astype(jnp.float32))
        post = post_ref[...]
    value = proj_ref[:, hc * dim : (hc + 1) * dim].astype(jnp.float32)
    signal = gamma_ref[...].astype(jnp.float32) * _rms(value, eps)
    live = live_ref[...].astype(jnp.float32)
    for i in range(hc):
        cols = pl.ds(i * dim, dim)
        h = h_ref[:, cols].astype(jnp.float32)
        if out is not None and post is not None:
            h = _bf16(post[:, i : i + 1] * out + h)
        key = _bf16(
            _rms(proj_ref[:, cols].astype(jnp.float32), eps)
            * key_w[i : i + 1, :].astype(jnp.float32)
        )
        query = _bf16(_rms(h, eps) * query_w[i : i + 1, :].astype(jnp.float32))
        dot = _bf16(jnp.sum(_bf16(key * query), axis=-1, keepdims=True))
        dot = _bf16(dot * dim**-0.5)
        magnitude = _bf16(jnp.sqrt(jnp.maximum(jnp.abs(dot), 1e-6)))
        gate = _bf16(jax.nn.sigmoid(jnp.sign(dot) * magnitude))
        update = _bf16((gate + scale_w[i : i + 1, :].astype(jnp.float32)) * signal)
        h_out_ref[:, cols] = (h + update * live).astype(h_out_ref.dtype)


@functools.partial(
    jax.jit, static_argnames=("eps", "out_norm_eps", "block_tokens", "interpret")
)
def engram_update(
    hidden: jax.Array,
    out: jax.Array | None,
    post: jax.Array | None,
    out_norm: jax.Array | None,
    proj: jax.Array,
    live: jax.Array,
    key_norm: jax.Array,
    query_norm: jax.Array,
    hc_scale: jax.Array,
    gamma: jax.Array,
    *,
    eps: float,
    out_norm_eps: float = 0.0,
    block_tokens: int = _BLOCK_TOKENS,
    interpret: bool = False,
) -> jax.Array:
    """The residual streams after the Engram update.

    Args:
        hidden: `[T, hc * d]` bf16 residual streams.
        out: `[T, d]` previous block output to add first, or None.
        post: `[T, hc]` f32 post gates for `out`.
        out_norm: `[d]` RMSNorm weight for `out`, or None to add it as is.
        proj: `[T, (hc + 1) * d]` bf16 all-reduced keys and value.
        live: `[T, 1]`, 1 for tokens with Engram buckets, else 0.
        key_norm, query_norm, hc_scale: `[hc, d]` bf16.
        gamma: `[d]` bf16.
        eps: The Engram norms' epsilon.
        out_norm_eps: `out_norm`'s epsilon.
        interpret: Run the Pallas interpreter (CPU tests).

    Returns:
        `[T, hc * d]` bf16 streams.
    """
    num_tokens, width = hidden.shape
    hc, dim = key_norm.shape
    assert width == hc * dim and proj.shape == (num_tokens, (hc + 1) * dim)
    add = out is not None
    block = min(block_tokens, num_tokens)

    def rows(cols):
        return pl.BlockSpec((block, cols), lambda i: (i, 0))

    vmem = pl.BlockSpec(memory_space=pltpu.VMEM)
    args, specs = [hidden], [rows(width)]
    if add:
        assert post is not None
        args += [out, post]
        specs += [rows(dim), rows(hc)]
        if out_norm is not None:
            args.append(out_norm.reshape(1, dim))
            specs.append(vmem)
    args += [
        proj,
        live.reshape(num_tokens, 1),
        key_norm,
        query_norm,
        hc_scale,
        gamma.reshape(1, dim),
    ]
    specs += [rows((hc + 1) * dim), rows(1)] + [vmem] * 4
    return pl.pallas_call(
        functools.partial(
            _update_kernel,
            hc=hc,
            eps=eps,
            add=add,
            out_norm=out_norm is not None,
            out_norm_eps=out_norm_eps,
        ),
        grid=(pl.cdiv(num_tokens, block),),
        in_specs=specs,
        out_specs=rows(width),
        out_shape=jax.ShapeDtypeStruct(hidden.shape, hidden.dtype),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("arbitrary",),
            vmem_limit_bytes=scoped_vmem_limit(interpret=interpret),
        ),
        interpret=interpret,
        name="hy4_flash_engram_update",
    )(*args)
