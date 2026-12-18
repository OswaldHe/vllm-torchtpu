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
"""Hy4-Flash top-k selection: the gated IndexPool (DSA layers) and windows.

IndexPool, as in upstream vLLM's `hy_v4_flash` (coarse-only, gated pooling):

- Each token has a 128-dim key `RMSNorm(token_key_projection(h))`. Every
  complete group of `ratio` (4) consecutive tokens is pooled into one key: a
  per-lane softmax over the members of `gate + intra_group_ape[member]`
  weights the members' `value`s (`key_projection` gives value and gate,
  fp32), then RMSNorm.
- Pooled keys and indexer queries get RoPE on lanes 64..127 (interleaved
  pairs; a pooled key at its group's first position), a 128-point Hadamard
  transform and power-of-two FP8 quantization.
- A query at position `p` scores the complete groups before its own,
  `g < p // ratio`, as `sum_h w_h * relu(q_h . k_g)`, keeps the best
  `group_topk - 1` groups, and attends to their tokens plus its own group's
  tokens up to `p` (the tail). Indices are packed ascending, `-1` padded.

The token keys and pooled keys live in two per-layer side caches addressed by
the MLA block table: `raw [num_blocks + 1, block_size, 128]` and
`pool [num_blocks + 1, block_size // ratio, 128]` (bf16). Block `num_blocks`
is a scratch block that padded tokens write to. Pooled keys are stored
dequantized: an FP8 value times a power-of-two scale is exact in bf16.
"""

from __future__ import annotations

import functools

import jax
import jax.numpy as jnp
import numpy as np

INDEX_DIM = 128
ROPE_DIM = 64
FP8_MAX = 448.0
_BIG = np.int32(2**30)


def _hadamard(n: int) -> np.ndarray:
    """Sylvester Hadamard matrix scaled to be orthonormal."""
    index = np.arange(n)
    bits = np.bitwise_and(index[:, None], index[None, :])
    parity = np.vectorize(lambda v: bin(int(v)).count("1") & 1)(bits)
    return ((1 - 2 * parity) / np.sqrt(n)).astype(np.float32)


_HADAMARD_128 = _hadamard(INDEX_DIM)


def rope_hadamard_quant(
    x: jax.Array, positions: jax.Array, theta: float
) -> tuple[jax.Array, jax.Array]:
    """RoPE the last 64 lanes, Hadamard-transform and FP8-quantize.

    Args:
        x: `[..., 128]` bf16 rows.
        positions: `[...]` integer RoPE positions.
        theta: RoPE base.

    Returns:
        The FP8 values as f32 (`[..., 128]`) and the power-of-two scales
        (`[...]`, f32), as upstream's `_rotate_fwht_quantize`.
    """
    x = x.astype(jnp.float32)
    inv = theta ** (-jnp.arange(0, ROPE_DIM, 2, dtype=jnp.float32) / ROPE_DIM)
    freq = positions.astype(jnp.float32)[..., None] * inv
    cos, sin = jnp.cos(freq), jnp.sin(freq)
    even = x[..., ROPE_DIM::2]
    odd = x[..., ROPE_DIM + 1 :: 2]
    r0 = (even * cos - odd * sin).astype(jnp.bfloat16).astype(jnp.float32)
    r1 = (odd * cos + even * sin).astype(jnp.bfloat16).astype(jnp.float32)
    v = jnp.concatenate([x[..., :ROPE_DIM], r0, r1], axis=-1)
    y = jnp.matmul(v, jnp.asarray(_HADAMARD_128), precision=jax.lax.Precision.HIGHEST)
    amax = jnp.max(jnp.abs(y), axis=-1)
    scale = jnp.exp2(jnp.ceil(jnp.log2(jnp.maximum(amax, 1e-4) / FP8_MAX)))
    q = jnp.clip(y / scale[..., None], -FP8_MAX, FP8_MAX)
    q = q.astype(jnp.float8_e4m3fn).astype(jnp.float32)
    return q, scale


def _token_requests(
    num_tokens: int,
    seq_lens: jax.Array,
    query_start_loc: jax.Array,
    distribution: jax.Array,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Each token's request, position and liveness (padding is not live)."""
    num_seqs = seq_lens.shape[0]
    token = jnp.arange(num_tokens, dtype=jnp.int32)
    total = query_start_loc[distribution[2]]
    request = jnp.searchsorted(query_start_loc[1:], token, side="right")
    request = jnp.clip(request, 0, num_seqs - 1).astype(jnp.int32)
    start = query_start_loc[request]
    q_len = query_start_loc[request + 1] - start
    position = seq_lens[request] - q_len + token - start
    live = (token < total) & (position >= 0)
    return request, jnp.where(live, position, 0), live


def window_topk(
    seq_lens: jax.Array,
    query_start_loc: jax.Array,
    distribution: jax.Array,
    *,
    num_tokens: int,
    window: int,
) -> jax.Array:
    """`[num_tokens, window]` causal window indices, packed, `-1` padded."""
    _, position, live = _token_requests(
        num_tokens, seq_lens, query_start_loc, distribution
    )
    start = jnp.maximum(position - window + 1, 0)
    index = start[:, None] + jnp.arange(window, dtype=jnp.int32)[None, :]
    index = jnp.where(index <= position[:, None], index, -1)
    # Padded tokens keep one entry: the sparse kernel needs one per row.
    first = jnp.arange(window) == 0
    return jnp.where(live[:, None], index, jnp.where(first, 0, -1)).astype(jnp.int32)


def indexpool_topk(
    query: jax.Array,
    head_weights: jax.Array,
    token_keys: jax.Array,
    seq_lens: jax.Array,
    block_tables: jax.Array,
    query_start_loc: jax.Array,
    distribution: jax.Array,
    raw_cache: jax.Array,
    pool_cache: jax.Array,
    key_projection: jax.Array,
    ape: jax.Array,
    key_norm: jax.Array,
    *,
    theta: float,
    eps: float,
    group_topk: int,
    width: int,
    chunk_tokens: int,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Write this step's keys and select each token's attended positions.

    Args:
        query: `[T, H, 128]` bf16 `query_projection(q_c)`.
        head_weights: `[T, H]` `head_weight_projection(hidden)`.
        token_keys: `[T, 128]` bf16 normalized token keys.
        seq_lens, block_tables, query_start_loc, distribution: the MLA
            layers' attention metadata (`block_tables` flattened
            `[num_seqs * pages_per_seq]`).
        raw_cache: `[num_blocks + 1, block_size, 128]` bf16 token keys.
        pool_cache: `[num_blocks + 1, block_size // ratio, 128]` bf16
            dequantized pooled keys.
        key_projection: `[256, 128]` f32 (value rows, then gate rows).
        ape: `[ratio, 128]` f32 intra-group position bias.
        key_norm: `[128]` f32 pooled-key RMSNorm weight.
        theta: The layer's RoPE base.
        eps: RMSNorm epsilon.
        group_topk: Upstream `compressed_indexer_group_topk`; the selection
            keeps `group_topk - 1` groups plus the tail.
        width: Output width (`group_topk * ratio`).
        chunk_tokens: Tokens scored per step of the scoring loop.

    Returns:
        `[T, width]` int32 positions, and the updated raw and pool caches.
    """
    num_tokens, num_heads, _ = query.shape
    num_seqs = seq_lens.shape[0]
    pages_per_seq = block_tables.shape[0] // num_seqs
    scratch = raw_cache.shape[0] - 1
    block_size = raw_cache.shape[1]
    ratio = ape.shape[0]
    groups_per_block = pool_cache.shape[1]
    assert groups_per_block * ratio == block_size
    table = block_tables.reshape(num_seqs, pages_per_seq)

    request, position, live = _token_requests(
        num_tokens, seq_lens, query_start_loc, distribution
    )

    def page_of(req, pos):
        page = table[req, jnp.clip(pos // block_size, 0, pages_per_seq - 1)]
        return jnp.clip(page, 0, scratch)

    # 1. This step's token keys.
    page = jnp.where(live, page_of(request, position), scratch)
    raw_cache = raw_cache.at[page, jnp.where(live, position % block_size, 0)].set(
        token_keys.astype(raw_cache.dtype)
    )

    # 2. Pool the groups that this step completes (their last member is here).
    completes = live & (position % ratio == ratio - 1)
    group = position // ratio
    members = group[:, None] * ratio + jnp.arange(ratio, dtype=jnp.int32)[None, :]
    member_pages = page_of(request[:, None], members)
    raw = raw_cache[member_pages, members % block_size].astype(jnp.float32)
    projected = jnp.einsum(
        "tkd,ed->tke", raw, key_projection, precision=jax.lax.Precision.HIGHEST
    )
    value = projected[..., :INDEX_DIM]
    gate = projected[..., INDEX_DIM:] + ape[None]
    pooled = jnp.sum(jax.nn.softmax(gate, axis=1) * value, axis=1)
    rstd = jax.lax.rsqrt(jnp.mean(pooled * pooled, axis=-1, keepdims=True) + eps)
    pooled = (pooled * rstd * key_norm).astype(jnp.bfloat16)
    k8, k_scale = rope_hadamard_quant(pooled, group * ratio, theta)
    pooled_key = (k8 * k_scale[:, None]).astype(pool_cache.dtype)
    pool_page = jnp.where(completes, page_of(request, group * ratio), scratch)
    pool_row = jnp.where(completes, group % groups_per_block, 0)
    pool_cache = pool_cache.at[pool_page, pool_row].set(pooled_key)

    # 3. Queries: RoPE/Hadamard/FP8, scales folded into the head weights.
    q8, q_scale = rope_hadamard_quant(query, position[:, None], theta)
    weights = (
        head_weights.astype(jnp.float32) * (num_heads**-0.5 * INDEX_DIM**-0.5) * q_scale
    )

    # 4. Score every visible group, keep the best, expand to positions.
    num_groups = pages_per_seq * groups_per_block
    budget = min(group_topk - 1, num_groups)
    # Padding tokens see no groups.
    upper = jnp.where(live, position // ratio, 0)
    pad = -num_tokens % chunk_tokens
    num_chunks = (num_tokens + pad) // chunk_tokens

    def chunked(x):
        x = jnp.pad(x, [(0, pad)] + [(0, 0)] * (x.ndim - 1))
        return x.reshape(num_chunks, chunk_tokens, *x.shape[1:])

    def top_groups(scores, w_c, upper_c):
        logits = jnp.einsum("chg,ch->cg", jax.nn.relu(scores), w_c)
        visible = jnp.arange(num_groups, dtype=jnp.int32)[None, :] < upper_c[:, None]
        logits = jnp.where(visible, logits, -jnp.inf)
        values, index = jax.lax.top_k(logits, budget)
        chosen = values > -jnp.inf
        return jnp.sort(jnp.where(chosen, index, _BIG), axis=-1)

    def per_token(q_c, w_c, req_c, upper_c):
        pages = jnp.clip(table[req_c], 0, scratch)
        keys = pool_cache[pages].reshape(chunk_tokens, num_groups, INDEX_DIM)
        scores = jnp.einsum(
            "chd,cgd->chg", q_c, keys, preferred_element_type=jnp.float32
        )
        return top_groups(scores, w_c, upper_c)

    def one_request(q_c, w_c, req_c, upper_c):
        # Every token that sees a group belongs to `req_c[0]`: gather its
        # keys once (prefill chunks).
        pages = jnp.clip(table[req_c[0]], 0, scratch)
        keys = pool_cache[pages].reshape(num_groups, INDEX_DIM)
        scores = jnp.einsum(
            "chd,gd->chg", q_c, keys, preferred_element_type=jnp.float32
        )
        return top_groups(scores, w_c, upper_c)

    def every_visible(q_c, w_c, req_c, upper_c):
        # No token sees more groups than the budget: all are selected, in
        # order (short contexts).
        index = jnp.arange(budget, dtype=jnp.int32)[None, :]
        return jnp.where(index < upper_c[:, None], index, _BIG)

    def select(args):
        q_c, w_c, req_c, upper_c = args
        q_c = q_c.astype(jnp.bfloat16)
        single = jnp.all((req_c == req_c[0]) | (upper_c == 0))
        branch = jnp.where(jnp.max(upper_c) <= budget, 0, jnp.where(single, 1, 2))
        return jax.lax.switch(
            branch, (every_visible, one_request, per_token), q_c, w_c, req_c, upper_c
        )

    groups = jax.lax.map(
        select, (chunked(q8), chunked(weights), chunked(request), chunked(upper))
    ).reshape(-1, budget)[:num_tokens]

    num_chosen = jnp.sum(groups < _BIG, axis=-1)
    expanded = groups[:, :, None] * ratio + jnp.arange(ratio, dtype=jnp.int32)
    expanded = expanded.reshape(num_tokens, budget * ratio)
    column = jnp.arange(width, dtype=jnp.int32)[None, :]
    from_groups = jnp.take_along_axis(
        expanded, jnp.clip(column, 0, budget * ratio - 1), axis=1
    )
    tail_member = column - num_chosen[:, None] * ratio
    tail = upper[:, None] * ratio + tail_member
    out = jnp.where(
        column < num_chosen[:, None] * ratio,
        from_groups,
        jnp.where(
            (tail_member >= 0) & (tail_member < ratio) & (tail <= position[:, None]),
            tail,
            -1,
        ),
    )
    first = column == 0
    out = jnp.where(live[:, None], out, jnp.where(first, 0, -1))
    return out.astype(jnp.int32), raw_cache, pool_cache


def make_indexpool_fn(
    *, theta: float, eps: float, group_topk: int, width: int, chunk_tokens: int
):
    return functools.partial(
        indexpool_topk,
        theta=theta,
        eps=eps,
        group_topk=group_topk,
        width=width,
        chunk_tokens=chunk_tokens,
    )
