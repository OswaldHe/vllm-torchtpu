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
"""Hy4-Flash IndexPool group selection on the SparseCores' vector subcores.

The TensorCore selection (`indexpool._select_words`) finds each row's
`budget`-th largest score by 49 counting passes over the row: 32 for its
bits, 16 for the lowest groups among ties. A vector subcore builds a
histogram instead: one pass per key byte, scattering each key's byte into
256 buckets (`plsc.addupdate_scatter`), and the bucket holding the k-th key
gives that byte. It stops as soon as every key sharing the found prefix is
kept, usually after 3 of the 4 bytes. On a v6e it selects a row of 2048
groups in about 7 us (10 us from the TensorCore's view, launch included)
against 24 us on the TensorCore, and up to 32 rows at once in about the same
time, where the TensorCore's time grows with the rows.

Subcore `w` (the cores interleaved, so that few rows still use both) takes
rows `w, w + workers, ...`, fetching the next row's keys during the current
one. The kernel is kept small: its code is loaded at each call, and an
unrolled kernel spends more on the load than it gains.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
from jax.experimental.pallas import tpu_sc as plsc

from vllm_torchtpu.kernels.cost_estimate import estimate
from vllm_torchtpu.kernels.sparse_core import core_map_helper

_INT_MIN = np.int32(-(2**31))
_BUCKETS = 256
# The `meta` entries before the rows' visible group counts: the row count,
# filling one vector of the smallest SparseCore.
META_HEAD = 8


def _select_kernel(
    keys_hbm,  # [R, Gk] f32 bits of int32 sort keys
    meta_hbm,  # [META_HEAD + R] int32
    out_hbm,  # [T, 1, W] int32
    keys_v,  # [2 * Gk] f32: two rows' keys
    hist,  # [_BUCKETS]
    suffix,  # [_BUCKETS]: count(digit >= b)
    words,  # [W]
    meta_v,  # [META_HEAD + R]
    sems,  # DMA [2]
    *,
    budget: int,
    lanes: int,
    workers: int,
    num_cores: int,
):
    rows, gk = keys_hbm.shape
    width = words.shape[0]
    block = 32 * lanes  # groups per vector of words
    wid = lax.axis_index("subcore") * num_cores + lax.axis_index("core")
    lane = lax.iota(jnp.int32, lanes)
    pltpu.sync_copy(meta_hbm, meta_v)
    num_rows = meta_v[pl.ds(0, lanes)][0]

    def scalar_at(ref, i):
        v = ref[pl.ds(pl.multiple_of(i - (i & (lanes - 1)), lanes), lanes)]
        return jnp.sum(jnp.where(lane == (i & (lanes - 1)), v, 0))

    def upper_of(r):
        return scalar_at(meta_v, META_HEAD + r)

    def key_blocks(r):
        """Blocks of keys row `r` reads: those of the groups it sees, if it
        selects."""
        u = upper_of(r)
        return jnp.where(u > budget, (jnp.minimum(u, gk) + block - 1) // block, 0)

    def fetch(r, slot, wait):
        @pl.loop(0, key_blocks(r))
        def _(j):
            copy = pltpu.make_async_copy(
                keys_hbm.at[r, pl.ds(pl.multiple_of(j * block, block), block)],
                keys_v.at[pl.ds(pl.multiple_of(slot * gk + j * block, block), block)],
                sems.at[slot],
            )
            if wait:
                copy.wait()
            else:
                copy.start()

    mine = jnp.maximum(num_rows - wid + workers - 1, 0) // workers

    @pl.when(mine > 0)
    def _():
        fetch(wid, 0, False)

    @pl.loop(0, mine)
    def _(it):
        r = wid + it * workers
        slot = it & 1
        u = upper_of(r)
        over = u > budget
        nblk = key_blocks(r)
        nv = (u + lanes - 1) // lanes

        @pl.when(it + 1 < mine)
        def _():
            fetch(r + workers, 1 - slot, False)

        fetch(r, slot, True)

        def at(i):
            return pl.ds(pl.multiple_of(slot * gk + i * lanes, lanes), lanes)

        def load(i):
            return lax.bitcast_convert_type(keys_v[at(i)], jnp.int32)

        def store(i, key):
            keys_v[at(i)] = lax.bitcast_convert_type(key, jnp.float32)

        def find(need):
            """The largest digit b with count(digit >= b) >= need, the
            count above it and the count at it."""

            def body(j, carry):
                above, n_short = carry
                v = pl.multiple_of((_BUCKETS // lanes - 1 - j) * lanes, lanes)
                h = hist[pl.ds(v, lanes)]
                s = above + jnp.sum(h) - plsc.cumsum(h) + h
                suffix[pl.ds(v, lanes)] = s
                return jnp.max(s), n_short + jnp.sum(jnp.where(s < need, 1, 0))

            zero = jnp.int32(0)
            _, n_short = lax.fori_loop(
                0, _BUCKETS // lanes, body, (zero, zero), unroll=2
            )
            b = _BUCKETS - 1 - n_short
            at_b = scalar_at(suffix, b)
            above = jnp.where(
                b < _BUCKETS - 1, scalar_at(suffix, jnp.minimum(b + 1, _BUCKETS - 1)), 0
            )
            return b, above, at_b - above

        def digit_pass(carry):
            """Histogram key byte `d` (most significant first) of the keys
            with the prefix found so far."""
            d, prefix, need, _ = carry
            shift = 24 - 8 * d

            @plsc.parallel_loop(0, _BUCKETS // lanes, unroll=4)
            def _(i):
                hist[pl.ds(i * lanes, lanes)] = jnp.zeros((lanes,), jnp.int32)

            # The top byte holds the sign: flipping its high bit orders its
            # digits as the keys.
            flip = jnp.where(d == 0, 128, 0)

            @plsc.parallel_loop(0, nv, unroll=4)
            def _(i):
                s = load(i)
                ok = jnp.logical_or(d == 0, (s >> (shift + 8)) == prefix)
                plsc.addupdate_scatter(
                    hist,
                    [((s >> shift) & 255) ^ flip],
                    jnp.ones((lanes,), jnp.int32),
                    mask=jnp.logical_and(i * lanes + lane < u, ok),
                )

            b, above, at_b = find(need)
            prefix = jnp.where(d == 0, ((b ^ 128) << 24) >> 24, (prefix << 8) | b)
            return d + 1, prefix, need - above, at_b

        def radix():
            # Groups the row cannot see sink below every key it can.
            @plsc.parallel_loop(u // lanes, nblk * (block // lanes))
            def _(i):
                store(i, jnp.where(i * lanes + lane < u, load(i), _INT_MIN))

            # Until every key with the prefix is kept (at == need).
            d, prefix, need, at_b = lax.while_loop(
                lambda c: jnp.logical_and(c[0] < 4, c[3] > c[2]),
                digit_pass,
                (jnp.int32(0), jnp.int32(0), jnp.int32(budget), jnp.int32(1 << 30)),
            )
            kth = prefix << (32 - 8 * d)  # the least key with the prefix

            # `at_b` keys equal the k-th and its `need` lowest groups are
            # kept: the rest drop below it.
            @pl.when(at_b > need)
            def _():
                def body(i, seen):
                    s = load(i)
                    eq = s == kth
                    rank = plsc.cumsum(jnp.where(eq, 1, 0)) + seen
                    store(i, jnp.where(eq & (rank > need), kth - 1, s))
                    return seen + jnp.sum(jnp.where(eq, 1, 0))

                lax.fori_loop(0, nv, body, jnp.int32(0))

            return kth

        kth = lax.cond(over, radix, lambda: jnp.int32(0))

        # Lane l of vector j builds word `lanes * j + l` from groups
        # `32 * (lanes * j + l) + b`.
        @plsc.parallel_loop(0, nblk)
        def _(j):
            first = slot * gk + j * block + 32 * lane
            acc = jnp.zeros((lanes,), jnp.int32)
            for b in range(32):
                s = lax.bitcast_convert_type(plsc.load_gather(keys_v, [first + b]), jnp.int32)
                acc = acc | jnp.where(s >= kth, jnp.int32(np.uint32(1 << b).view(np.int32)), 0)
            words[pl.ds(j * lanes, lanes)] = acc

        # Every row keeps its own group; a row within the budget keeps all
        # it sees.
        @plsc.parallel_loop(0, width // lanes)
        def _(j):
            d = u - (j * lanes + lane) * 32  # bit of the own group, if in 0..31
            own = jnp.where((d >= 0) & (d < 32), jnp.int32(1) << jnp.clip(d, 0, 31), 0)
            low = jnp.where(
                d >= 31,
                -1,
                jnp.where(d < 0, 0, (jnp.int32(1) << jnp.clip(d + 1, 0, 31)) - 1),
            )
            chosen = jnp.where(j < nblk, words[pl.ds(j * lanes, lanes)], 0)
            words[pl.ds(j * lanes, lanes)] = jnp.where(over, chosen | own, low)

        pltpu.sync_copy(words, out_hbm.at[r, 0])


def select_words(
    keys: jax.Array,
    meta: jax.Array,
    *,
    tokens: int,
    width: int,
    budget: int,
    sc_info,
) -> jax.Array:
    """Each row's best `budget` groups and its own, as group bits.

    Args:
        keys: `[R, Gk]` f32 holding the bits of int32 sort keys (in the f32
            scores' order), as the TensorCore leaves them (`_to_keys`); a
            row's entries at or past its visible group count are ignored, and
            rows within the budget are not read. `Gk` is a multiple of
            `32 * lanes`.
        meta: `[META_HEAD + R]` int32: the row count `n` first, then each
            row's visible group count (its own group).
        tokens: Rows of the output, at least `n`.
        width: Words per row, a multiple of the lanes.
        budget: Groups kept besides the own group.
        sc_info: The chip's `SparseCoreInfo`.

    Returns:
        `[tokens, 1, width]` int32, rows `< n` written; ties at the
        `budget`-th score keep the lowest groups.
    """
    rows, gk = keys.shape
    lanes = sc_info.num_lanes
    assert keys.dtype == jnp.float32, keys.dtype
    assert meta.shape == (META_HEAD + rows,), (meta.shape, rows)
    assert gk % (32 * lanes) == 0 and width % lanes == 0, (gk, width, lanes)
    assert lanes <= META_HEAD, lanes
    workers = sc_info.num_cores * sc_info.num_subcores
    return core_map_helper.kernel(
        lambda *refs: _select_kernel(
            *refs,
            budget=budget,
            lanes=lanes,
            workers=workers,
            num_cores=sc_info.num_cores,
        ),
        out_type=jax.ShapeDtypeStruct((tokens, 1, width), jnp.int32),
        mesh=plsc.VectorSubcoreMesh(
            core_axis_name="core",
            subcore_axis_name="subcore",
            num_cores=sc_info.num_cores,
        ),
        scratch_types=[
            pltpu.VMEM((2 * gk,), jnp.float32),
            pltpu.VMEM((_BUCKETS,), jnp.int32),
            pltpu.VMEM((_BUCKETS,), jnp.int32),
            pltpu.VMEM((width,), jnp.int32),
            pltpu.VMEM((META_HEAD + rows,), jnp.int32),
            pltpu.SemaphoreType.DMA((2,)),
        ],
        # `plsc.cumsum` lowers only without the layout passes.
        compiler_params=pltpu.CompilerParams(needs_layout_passes=False),
        # Upper bounds: up to 4 histogram passes and the pack over each row.
        cost_estimate=estimate(
            bytes_accessed=keys.size * 4 + meta.size * 4 + rows * width * 4
        ),
        name="hy4_flash_indexpool_select_sc",
    )(
        # The vector subcores read HBM: XLA may otherwise leave a small
        # operand in the TensorCore's VMEM.
        pltpu.with_memory_space_constraint(keys, pltpu.HBM),
        pltpu.with_memory_space_constraint(meta, pltpu.HBM),
    )
