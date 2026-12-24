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
"""Prototype: SparseCore exact top-`budget` group selection -> packed words (indexpool `_select_words` semantics)."""
import functools
import jax, jax.numpy as jnp, numpy as np
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
from jax.experimental.pallas import tpu_sc as plsc

L = 8
INT_MIN = np.int32(-(2**31))


def reference(scores, upper, budget, width):
    """NumPy model of `_select_words` (ties to the lower index)."""
    R, G = scores.shape
    out = np.zeros((R, width), np.uint32)
    for r in range(R):
        u = int(upper[r]); g = np.arange(G)
        vis = g < u
        if u > budget:
            order = np.lexsort((g[vis], -scores[r, vis].astype(np.float64)))
            keep = np.zeros(G, bool); keep[g[vis][order[:budget]]] = True
        else:
            keep = vis.copy()
        if u < G:
            keep[u] = True
        for gg in np.nonzero(keep)[0]:
            out[r, gg // 32] |= np.uint32(1) << np.uint32(gg % 32)
    return out.view(np.int32)


def sc_select(scores, upper, *, budget, width, num_cores=2, num_subcores=16, skip=()):
    R, G = scores.shape
    assert G % (32 * L) == 0 and width % L == 0 and R % L == 0
    workers = num_cores * num_subcores
    mesh = plsc.VectorSubcoreMesh(core_axis_name="core", subcore_axis_name="subcore", num_cores=num_cores)
    nv = G // L

    @functools.partial(
        pl.kernel,
        out_type=jax.ShapeDtypeStruct((R, width), jnp.int32),
        mesh=mesh,
        compiler_params=pltpu.CompilerParams(needs_layout_passes=False),
        scratch_types=[pltpu.VMEM((G,), jnp.int32), pltpu.VMEM((256,), jnp.int32),
                       pltpu.VMEM((width,), jnp.int32), pltpu.VMEM((R,), jnp.int32)],
    )
    def k(s_hbm, u_hbm, o_hbm, keys, hist, words, upper_v):
        wid = lax.axis_index("core") * num_subcores + lax.axis_index("subcore")
        lane = lax.iota(jnp.int32, L)
        pltpu.sync_copy(u_hbm, upper_v)

        @pl.loop(wid, R, step=workers)
        def _(r):
            pltpu.sync_copy(s_hbm.at[r], keys.bitcast(jnp.float32) if False else keys)
            uv = upper_v[pl.ds(pl.multiple_of(r - (r & (L - 1)), L), L)]
            u = jnp.sum(jnp.where(lane == (r & (L - 1)), uv, 0))

            # f32 bits -> int32 keys in the floats' order (in place).
            @pl.loop(0, nv)
            def _(i):
                b = keys[pl.ds(i * L, L)]
                keys[pl.ds(i * L, L)] = jnp.where(b < 0, b ^ jnp.int32(0x7FFFFFFF), b)

            def radix():
                hi = jnp.int32(0); need = jnp.int32(budget)
                for d in range(4):
                    shift = 24 - 8 * d

                    @pl.loop(0, 256 // L)
                    def _(i):
                        hist[pl.ds(i * L, L)] = jnp.zeros((L,), jnp.int32)

                    @pl.loop(0, 0 if 'scatter' in skip else nv)
                    def _(i):
                        s = keys[pl.ds(i * L, L)]
                        m = (i * L + lane) < u
                        if d == 0:
                            dig = ((s >> 24) & 255) ^ 128
                        else:
                            dig = (s >> shift) & 255
                            m = m & ((s >> (shift + 8)) == hi)
                        plsc.addupdate_scatter(hist, [dig], jnp.ones((L,), jnp.int32), mask=m)

                    def find(j, c):
                        found, b, above, cum = c
                        v = 256 // L - 1 - j
                        h = hist[pl.ds(pl.multiple_of(v * L, L), L)]
                        tot = jnp.sum(h)
                        cs = plsc.cumsum(h)
                        S = cum + tot - cs + h  # count(digit >= v*L + lane)
                        n_ok = jnp.sum(jnp.where(S >= need, 1, 0))
                        hit = jnp.logical_and(jnp.logical_not(found), cum + tot >= need)
                        nb = v * L + n_ok - 1
                        nabove = cum + jnp.sum(jnp.where(lane >= n_ok, h, 0))
                        return (jnp.logical_or(found, hit), jnp.where(hit, nb, b),
                                jnp.where(hit, nabove, above), cum + tot)

                    if 'find' in skip:
                        b, above = jnp.int32(200), jnp.int32(3)
                    else:
                      _, b, above, _ = lax.fori_loop(0, 256 // L, find, (False, jnp.int32(0), jnp.int32(0), jnp.int32(0)))
                    if d == 0:
                        hi = ((b ^ 128) << 24) >> 24  # sign-extend the top byte
                    else:
                        hi = (hi << 8) | b
                    need = need - above
                return hi, need

            over = u > budget
            kth, room = lax.cond(over, radix, lambda: (jnp.int32(0), jnp.int32(0)))

            @pl.loop(0, width // L)
            def _(j):
                words[pl.ds(j * L, L)] = jnp.zeros((L,), jnp.int32)

            def pack(i, carry):
                s = keys[pl.ds(pl.multiple_of(i * L, L), L)]
                g = i * L + lane
                vis = g < u
                eq = jnp.logical_and(vis, s == kth)
                c = plsc.cumsum(jnp.where(eq, 1, 0)) + carry
                take = jnp.logical_or(jnp.logical_and(vis, s > kth), jnp.logical_and(eq, c <= room))
                chosen = jnp.logical_or(jnp.where(over, take, vis), g == u)
                bits = jnp.where(chosen, jnp.int32(1) << (g & 31), 0)
                w = jnp.sum(bits)
                wi = i >> 2
                at = pl.multiple_of(wi - (wi & (L - 1)), L)
                words[pl.ds(at, L)] = words[pl.ds(at, L)] | jnp.where(lane == (wi & (L - 1)), w, 0)
                return carry + jnp.sum(jnp.where(eq, 1, 0))

            if 'pack' not in skip:
                lax.fori_loop(0, nv, pack, jnp.int32(0))
            pltpu.sync_copy(words, o_hbm.at[r])

    return k(lax.bitcast_convert_type(scores, jnp.int32), upper)
