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
"""A bf16 linear without bias, `out = x @ w.T`, in one TensorCore kernel.

`dense_matmul` keeps the weight a whole VMEM operand in vLLM's `[out, in]`
layout, so XLA can prefetch it while earlier ops run; token blocks reuse it.
`streamed_dense_matmul` is for a weight too large for VMEM (an lm_head): the
tokens stay whole in VMEM and the weight streams through in row blocks. The
product accumulates in f32 and is cast once to the output dtype (f32 for a
router's logits).
"""

from __future__ import annotations

import functools

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

_NT = (((1,), (1,)), ((), ()))  # x [m, k] . w [n, k]


def _kernel(x_ref, w_ref, out_ref):
    out = lax.dot_general(
        x_ref[...], w_ref[...], _NT, preferred_element_type=jnp.float32
    )
    out_ref[...] = out.astype(out_ref.dtype)


@functools.partial(jax.jit, static_argnames=("out_dtype", "block_tokens"))
def dense_matmul(
    x: jax.Array,
    w: jax.Array,
    *,
    out_dtype: jnp.dtype = jnp.bfloat16,
    block_tokens: int = 256,
) -> jax.Array:
    """`x @ w.T`.

    Args:
        x: `[T, K]` bf16.
        w: `[N, K]` bf16.
        out_dtype: The output dtype.
        block_tokens: tokens per grid step.

    Returns:
        `[T, N]` in `out_dtype`.
    """
    num_tokens, k = x.shape
    n = w.shape[0]
    assert x.dtype == w.dtype == jnp.bfloat16, (x.dtype, w.dtype)
    assert w.shape == (n, k), (w.shape, k)
    vmem_capacity = pltpu.get_tpu_info().vmem_capacity_bytes
    weight_bytes = w.size * w.dtype.itemsize
    if weight_bytes > vmem_capacity // 4:
        raise NotImplementedError(
            f"dense_matmul keeps its weight in VMEM: {weight_bytes / 2**20:.1f} MiB "
            f"exceed a quarter of the chip's {vmem_capacity / 2**20:.0f} MiB"
        )
    block = min(block_tokens, num_tokens)
    return pl.pallas_call(
        _kernel,
        grid=(pl.cdiv(num_tokens, block),),
        in_specs=[
            pl.BlockSpec((block, k), lambda i: (i, 0)),
            pl.BlockSpec(memory_space=pltpu.VMEM),
        ],
        out_specs=pl.BlockSpec((block, n), lambda i: (i, 0)),
        out_shape=jax.ShapeDtypeStruct((num_tokens, n), out_dtype),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("arbitrary",),
            # The weight (up to a quarter of VMEM) and the token blocks; the
            # rest stays free for XLA to prefetch the next ops' operands.
            vmem_limit_bytes=vmem_capacity * 3 // 8,
        ),
        name="dense_matmul",
    )(x, w)


@functools.partial(jax.jit, static_argnames=("out_dtype", "block_tokens", "block_rows"))
def streamed_dense_matmul(
    x: jax.Array,
    w: jax.Array,
    *,
    out_dtype: jnp.dtype = jnp.bfloat16,
    block_tokens: int = 512,
    block_rows: int = 1024,
) -> jax.Array:
    """`x @ w.T`, reading `w` once per `block_tokens` tokens, in row blocks.

    Args:
        x: `[T, K]` bf16 (a decode or sampling batch is one token block).
        w: `[N, K]` bf16.
        out_dtype: The output dtype.
        block_tokens: tokens per block, a multiple of 8.
        block_rows: weight rows per grid step, a multiple of 128.

    Returns:
        `[T, N]` in `out_dtype`.
    """
    num_tokens, k = x.shape
    n = w.shape[0]
    assert x.dtype == w.dtype == jnp.bfloat16, (x.dtype, w.dtype)
    assert w.shape == (n, k), (w.shape, k)
    assert block_tokens % 8 == 0 and block_rows % 128 == 0
    tokens, rows = min(block_tokens, num_tokens), min(block_rows, n)
    return pl.pallas_call(
        _kernel,
        grid=(pl.cdiv(num_tokens, tokens), pl.cdiv(n, rows)),
        in_specs=[
            pl.BlockSpec((tokens, k), lambda i, j: (i, 0)),
            pl.BlockSpec((rows, k), lambda i, j: (j, 0)),
        ],
        out_specs=pl.BlockSpec((tokens, rows), lambda i, j: (i, j)),
        out_shape=jax.ShapeDtypeStruct((num_tokens, n), out_dtype),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("arbitrary", "arbitrary"),
            # Double-buffered token, weight and output blocks: 23 MiB at
            # K = 3072 with f32 output.
            vmem_limit_bytes=pltpu.get_tpu_info().vmem_capacity_bytes // 2,
        ),
        name="streamed_dense_matmul",
    )(x, w)
