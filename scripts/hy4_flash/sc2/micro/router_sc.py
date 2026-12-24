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
"""Prototype: sigmoid top-k routing on the SparseCores' vector subcores.

Same contract as kernels/sigmoid_topk_router.py: weights [T, k] f32, ids
[T, k] int32 by descending biased score, ties to the lowest id.
"""
import functools

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
from jax.experimental.pallas import tpu_sc as plsc

from vllm_torchtpu.kernels.router_topk import NEG
from vllm_torchtpu.kernels.sparse_core import core_map_helper

_BUCKETS = 256
VARIANT = set()  # "nosig", "norank", "noradix", "2d"
_INT_MIN = np.int32(-(2**31))


def _sortable(x):
    bits = lax.bitcast_convert_type(x, jnp.int32)
    return jnp.where(bits < 0, bits ^ jnp.int32(0x7FFFFFFF), bits)


def _kernel(
    logits_hbm,  # [T, 1, E] f32
    bias_hbm,  # [L, 1, E] f32
    index_hbm,  # [lanes] int32: the layer's row of bias, then unused
    w_hbm,  # [T, 1, K] f32
    i_hbm,  # [T, 1, K] int32
    lv,  # [E] f32 logits, then scores
    bv,  # [E] f32 bias
    kv,  # [E] int32 keys
    hist,  # [256]
    suffix,  # [256]
    cand_k,  # [K + lanes] int32 keys of the chosen, id order
    cand_i,  # [K + lanes] int32 ids
    cand_s,  # [K + lanes] f32 scores
    out_i,  # [K] int32
    out_w,  # [K] f32
    idx_v,  # [lanes] int32
    *,
    topk,
    lanes,
    workers,
    num_cores,
    renormalize,
    scale,
):
    rows = logits_hbm.shape[0]
    experts = lv.shape[0]
    nv = experts // lanes
    wid = lax.axis_index("subcore") * num_cores + lax.axis_index("core")
    lane = lax.iota(jnp.int32, lanes)
    mine = jnp.maximum(rows - wid + workers - 1, 0) // workers

    def scalar_at(ref, i):
        v = ref[pl.ds(pl.multiple_of(i - (i & (lanes - 1)), lanes), lanes)]
        return jnp.sum(jnp.where(lane == (i & (lanes - 1)), v, 0))

    @pl.when(mine > 0)
    def _():
        pltpu.sync_copy(index_hbm, idx_v)
        layer = idx_v[...][0]
        pltpu.sync_copy(bias_hbm.at[layer, 0], bv)

    def find(need):
        def body(j, carry):
            above, n_short = carry
            v = pl.multiple_of((_BUCKETS // lanes - 1 - j) * lanes, lanes)
            h = hist[pl.ds(v, lanes)]
            s = above + jnp.sum(h) - plsc.cumsum(h) + h
            suffix[pl.ds(v, lanes)] = s
            return jnp.max(s), n_short + jnp.sum(jnp.where(s < need, 1, 0))

        zero = jnp.int32(0)
        _, n_short = lax.fori_loop(0, _BUCKETS // lanes, body, (zero, zero))
        b = _BUCKETS - 1 - n_short
        at_b = scalar_at(suffix, b)
        above = jnp.where(
            b < _BUCKETS - 1, scalar_at(suffix, jnp.minimum(b + 1, _BUCKETS - 1)), 0
        )
        return b, above, at_b - above

    def digit_pass(carry):
        d, prefix, need, _ = carry
        shift = 24 - 8 * d

        @plsc.parallel_loop(0, _BUCKETS // lanes, unroll=4)
        def _(i):
            hist[pl.ds(i * lanes, lanes)] = jnp.zeros((lanes,), jnp.int32)

        flip = jnp.where(d == 0, 128, 0)

        @plsc.parallel_loop(0, nv, unroll=4)
        def _(i):
            s = kv[pl.ds(i * lanes, lanes)]
            ok = jnp.logical_or(d == 0, (s >> (shift + 8)) == prefix)
            plsc.addupdate_scatter(
                hist,
                [((s >> shift) & 255) ^ flip],
                jnp.ones((lanes,), jnp.int32),
                mask=ok,
            )

        b, above, at_b = find(need)
        prefix = jnp.where(d == 0, ((b ^ 128) << 24) >> 24, (prefix << 8) | b)
        return d + 1, prefix, need - above, at_b

    @pl.loop(0, mine)
    def _(it):
        r = wid + it * workers
        pltpu.sync_copy(logits_hbm.at[r] if "2d" in VARIANT else logits_hbm.at[r, 0], lv)

        @plsc.parallel_loop(0, nv, unroll=4)
        def _(i):
            at = pl.ds(i * lanes, lanes)
            s = lv[at] if "nosig" in VARIANT else 1.0 / (1.0 + jnp.exp(-lv[at]))
            x = s + bv[at]
            x = jnp.where(x > NEG, x, NEG)
            lv[at] = s
            kv[at] = _sortable(x)

        d, prefix, need, at_b = (lambda f, c, i: i if "noradix" in VARIANT else lax.while_loop(f, c, i))(
            lambda c: jnp.logical_and(c[0] < 4, c[3] > c[2]),
            digit_pass,
            (jnp.int32(0), jnp.int32(0), jnp.int32(topk), jnp.int32(1 << 30)),
        )
        kth = prefix << (32 - 8 * d)

        # The chosen in id order: keys above the k-th, and the `need` lowest
        # ids among keys equal to it (all of them once the prefix is whole).
        def collect(i, carry):
            count, seen = carry
            at = pl.ds(i * lanes, lanes)
            s = kv[at]
            eq = s == kth
            rank = plsc.cumsum(jnp.where(eq, 1, 0)) + seen
            chosen = (s > kth) | (eq & (rank <= need))
            dst = pl.ds(count, lanes)
            plsc.store_compressed(cand_k.at[dst], s, mask=chosen)
            plsc.store_compressed(cand_i.at[dst], i * lanes + lane, mask=chosen)
            plsc.store_compressed(cand_s.at[dst], lv[at], mask=chosen)
            return (
                count + jnp.sum(jnp.where(chosen, 1, 0)),
                seen + jnp.sum(jnp.where(eq, 1, 0)),
            )

        lax.fori_loop(0, nv, collect, (jnp.int32(0), jnp.int32(0)))

        # Order: by key, descending; equal keys keep id order.
        for c in range(0 if "norank" in VARIANT else topk // lanes):
            at = pl.ds(c * lanes, lanes)
            keys, pos = cand_k[at], c * lanes + lane
            rank = jnp.zeros((lanes,), jnp.int32)
            for j in range(topk):
                kj = scalar_at(cand_k, j)
                rank += jnp.where((kj > keys) | ((kj == keys) & (j < pos)), 1, 0)
            plsc.store_scatter(out_i, [rank], cand_i[at])
            plsc.store_scatter(out_w, [rank], cand_s[at])

        neg_key = _sortable(jnp.float32(NEG))
        top = jnp.max(cand_k[pl.ds(0, lanes)])
        for c in range(1, topk // lanes):
            top = jnp.maximum(top, jnp.max(cand_k[pl.ds(c * lanes, lanes)]))
        w = [out_w[pl.ds(c * lanes, lanes)] for c in range(topk // lanes)]
        w = [jnp.where(top <= neg_key, jnp.nan, x) for x in w]
        if renormalize:
            total = w[0]
            for x in w[1:]:
                total = total + x
            total = jnp.maximum(jnp.sum(total), 1e-20)
            w = [x / total for x in w]
        if scale != 1.0:
            w = [x * scale for x in w]
        for c in range(topk // lanes):
            out_w[pl.ds(c * lanes, lanes)] = w[c]
        if "2d" in VARIANT:
            pltpu.sync_copy(out_w, w_hbm.at[r])
            pltpu.sync_copy(out_i, i_hbm.at[r])
        else:
            pltpu.sync_copy(out_w, w_hbm.at[r, 0])
            pltpu.sync_copy(out_i, i_hbm.at[r, 0])


def sigmoid_topk_router_sc(logits, bias, index, *, topk, renormalize, scale, sc_info):
    rows, experts = logits.shape
    lanes = sc_info.num_lanes
    assert experts % lanes == 0 and topk % lanes == 0
    workers = sc_info.num_cores * sc_info.num_subcores
    idx = jnp.zeros((lanes,), jnp.int32).at[0].set(index[0])
    w, i = core_map_helper.kernel(
        functools.partial(
            _kernel,
            topk=topk,
            lanes=lanes,
            workers=workers,
            num_cores=sc_info.num_cores,
            renormalize=renormalize,
            scale=float(scale),
        ),
        out_type=(
            jax.ShapeDtypeStruct((rows, topk) if "2d" in VARIANT else (rows, 1, topk), jnp.float32),
            jax.ShapeDtypeStruct((rows, topk) if "2d" in VARIANT else (rows, 1, topk), jnp.int32),
        ),
        mesh=plsc.VectorSubcoreMesh(
            core_axis_name="core", subcore_axis_name="subcore", num_cores=sc_info.num_cores
        ),
        scratch_types=[
            pltpu.VMEM((experts,), jnp.float32),
            pltpu.VMEM((experts,), jnp.float32),
            pltpu.VMEM((experts,), jnp.int32),
            pltpu.VMEM((_BUCKETS,), jnp.int32),
            pltpu.VMEM((_BUCKETS,), jnp.int32),
            pltpu.VMEM((topk + lanes,), jnp.int32),
            pltpu.VMEM((topk + lanes,), jnp.int32),
            pltpu.VMEM((topk + lanes,), jnp.float32),
            pltpu.VMEM((topk,), jnp.int32),
            pltpu.VMEM((topk,), jnp.float32),
            pltpu.VMEM((lanes,), jnp.int32),
        ],
        compiler_params=pltpu.CompilerParams(needs_layout_passes=False),
        name="sigmoid_topk_router_sc",
    )(
        pltpu.with_memory_space_constraint(logits if "2d" in VARIANT else logits.reshape(rows, 1, experts), pltpu.HBM),
        pltpu.with_memory_space_constraint(bias.reshape(bias.shape[0], 1, experts), pltpu.HBM),
        pltpu.with_memory_space_constraint(idx, pltpu.HBM),
    )
    return w.reshape(rows, topk), i.reshape(rows, topk)
