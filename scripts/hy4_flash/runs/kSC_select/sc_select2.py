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
"""SparseCore exact top-`budget` group selection, v2: pipelined loops, transposed pack, index cut for ties."""
import functools
import jax, jax.numpy as jnp, numpy as np
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
from jax.experimental.pallas import tpu_sc as plsc

L = 8


def sc_select(scores, upper, *, budget, width, num_cores=2, num_subcores=16, unroll=4, skip=()):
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

        def sortable(b):
            return jnp.where(b < 0, b ^ jnp.int32(0x7FFFFFFF), b)

        @pl.loop(wid, R, step=workers)
        def _(r):
            pltpu.sync_copy(s_hbm.at[r], keys)
            uv = upper_v[pl.ds(pl.multiple_of(r - (r & (L - 1)), L), L)]
            u = jnp.sum(jnp.where(lane == (r & (L - 1)), uv, 0))
            nvis = (u + L - 1) // L  # vregs holding visible groups

            def radix():
                hi = jnp.int32(0); need = jnp.int32(budget); last = jnp.int32(0)
                for d in range(4):
                    shift = 24 - 8 * d

                    @plsc.parallel_loop(0, 256 // L, unroll=4)
                    def _(i):
                        hist[pl.ds(i * L, L)] = jnp.zeros((L,), jnp.int32)

                    if "scatter" not in skip:
                        @plsc.parallel_loop(0, nvis, unroll=unroll)
                        def _(i):
                            s = sortable(keys[pl.ds(i * L, L)])
                            m = (i * L + lane) < u
                            if d == 0:
                                dig = ((s >> 24) & 255) ^ 128
                            else:
                                dig = (s >> shift) & 255
                                m = m & ((s >> (shift + 8)) == hi)
                            plsc.addupdate_scatter(hist, [dig], jnp.ones((L,), jnp.int32), mask=m)

                    def find(j, c):
                        found, b, above, cum, cnt = c
                        v = 256 // L - 1 - j
                        h = hist[pl.ds(pl.multiple_of(v * L, L), L)]
                        tot = jnp.sum(h)
                        cs = plsc.cumsum(h)
                        S = cum + tot - cs + h  # count(digit >= v*L + lane)
                        n_ok = jnp.sum(jnp.where(S >= need, 1, 0))
                        hit = jnp.logical_and(jnp.logical_not(found), cum + tot >= need)
                        nb = v * L + n_ok - 1
                        nabove = cum + jnp.sum(jnp.where(lane >= n_ok, h, 0))
                        ncnt = jnp.sum(jnp.where(lane == n_ok - 1, h, 0))
                        return (jnp.logical_or(found, hit), jnp.where(hit, nb, b),
                                jnp.where(hit, nabove, above), cum + tot, jnp.where(hit, ncnt, cnt))

                    z = jnp.int32(0)
                    _, b, above, _, last = lax.fori_loop(0, 256 // L, find, (False, z, z, z, z))
                    hi = (((b ^ 128) << 24) >> 24) if d == 0 else ((hi << 8) | b)
                    need = need - above
                # `last` keys equal the k-th; keep the `need` of them with the lowest indices.
                def cut_scan():
                    def body(i, c):
                        carry, cut = c
                        s = sortable(keys[pl.ds(pl.multiple_of(i * L, L), L)])
                        g = i * L + lane
                        eq = jnp.logical_and(g < u, s == hi)
                        cs = plsc.cumsum(jnp.where(eq, 1, 0)) + carry
                        # The last group whose running count stays within `need`.
                        cand = jnp.max(jnp.where(jnp.logical_and(eq, cs <= need), g, -1))
                        return carry + jnp.sum(jnp.where(eq, 1, 0)), jnp.maximum(cut, cand)
                    return lax.fori_loop(0, nvis, body, (jnp.int32(0), jnp.int32(-1)))[1]
                cut = lax.cond(last > need, cut_scan, lambda: jnp.int32(G))
                return hi, cut

            over = u > budget
            kth, cut = lax.cond(over, radix, lambda: (jnp.int32(np.iinfo(np.int32).min), jnp.int32(G)))

            if "pack" not in skip:
                # Word block j: 8 words, lane l builds word 8j + l from groups 32(8j + l) + b.
                @plsc.parallel_loop(0, width // L, unroll=2)
                def _(j):
                    base = j * 256 + 32 * lane
                    acc = jnp.zeros((L,), jnp.int32)
                    for b in range(32):
                        g = base + b
                        live = g < u
                        s = sortable(plsc.load_gather(keys, [jnp.minimum(g, G - 1)]))
                        take = jnp.logical_or(s > kth, jnp.logical_and(s == kth, g <= cut))
                        chosen = jnp.logical_or(jnp.logical_and(live, take), g == u)
                        acc = acc | jnp.where(chosen, jnp.int32(1 << b) if b < 31 else jnp.int32(-(2**31)), 0)
                    words[pl.ds(j * L, L)] = acc
            pltpu.sync_copy(words, o_hbm.at[r])

    return k(lax.bitcast_convert_type(scores, jnp.int32), upper)
