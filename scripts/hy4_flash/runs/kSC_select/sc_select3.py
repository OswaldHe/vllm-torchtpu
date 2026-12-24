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
"""SparseCore exact top-`budget` group selection, v3.

Input: int32 sort keys (f32 order; INT_MIN for groups the row cannot see) and
each row's own group `upper`. Output: packed group bits (indexpool words).
Radix select by bytes: two full histogram passes give the 16-bit prefix of
the k-th key; the keys sharing it are compacted (with their indices) and the
last two bytes are found over those alone. Ties at the k-th key keep the
lowest indices (as `lax.top_k`).
"""
import functools
import jax, jax.numpy as jnp, numpy as np
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
from jax.experimental.pallas import tpu_sc as plsc

L = 8
INT_MIN = np.int32(-(2**31))


def sortable_np(x):
    b = x.view(np.int32)
    return np.where(b < 0, b ^ np.int32(0x7FFFFFFF), b).astype(np.int32)


def sc_select(keys, upper, *, budget, width, num_cores=2, num_subcores=16, unroll=4, cand_max=None):
    R, G = keys.shape
    assert G % (32 * L) == 0 and width % L == 0 and R % L == 0
    workers = num_cores * num_subcores
    nv = G // L
    cand_max = cand_max or G
    mesh = plsc.VectorSubcoreMesh(core_axis_name="core", subcore_axis_name="subcore", num_cores=num_cores)

    @functools.partial(
        pl.kernel,
        out_type=jax.ShapeDtypeStruct((R, width), jnp.int32),
        mesh=mesh,
        compiler_params=pltpu.CompilerParams(needs_layout_passes=False),
        scratch_types=[pltpu.VMEM((G,), jnp.int32), pltpu.VMEM((256,), jnp.int32),
                       pltpu.VMEM((width,), jnp.int32), pltpu.VMEM((R,), jnp.int32),
                       pltpu.VMEM((cand_max + L,), jnp.int32), pltpu.VMEM((cand_max + L,), jnp.int32)],
    )
    def k(k_hbm, u_hbm, o_hbm, keys_v, hist, words, upper_v, cand_k, cand_i):
        # Interleave the cores so that few rows still use both.
        wid = lax.axis_index("subcore") * num_cores + lax.axis_index("core")
        lane = lax.iota(jnp.int32, L)
        pltpu.sync_copy(u_hbm, upper_v)

        def zero_hist():
            @plsc.parallel_loop(0, 256 // L, unroll=4)
            def _(i):
                hist[pl.ds(i * L, L)] = jnp.zeros((L,), jnp.int32)

        def find(need):
            """Largest digit b with count(digit >= b) >= need; count(digit > b); count(digit == b)."""
            def body(j, c):
                found, b, above, cum, cnt = c
                v = 256 // L - 1 - j
                h = hist[pl.ds(pl.multiple_of(v * L, L), L)]
                tot = jnp.sum(h)
                S = cum + tot - plsc.cumsum(h) + h
                n_ok = jnp.sum(jnp.where(S >= need, 1, 0))
                hit = jnp.logical_and(jnp.logical_not(found), cum + tot >= need)
                return (jnp.logical_or(found, hit),
                        jnp.where(hit, v * L + n_ok - 1, b),
                        jnp.where(hit, cum + jnp.sum(jnp.where(lane >= n_ok, h, 0)), above),
                        cum + tot,
                        jnp.where(hit, jnp.sum(jnp.where(lane == n_ok - 1, h, 0)), cnt))
            z = jnp.int32(0)
            _, b, above, _, cnt = lax.fori_loop(0, 256 // L, body, (False, z, z, z, z))
            return b, above, cnt

        @pl.loop(wid, R, step=workers)
        def _(r):
            pltpu.sync_copy(k_hbm.at[r], keys_v)
            uv = upper_v[pl.ds(pl.multiple_of(r - (r & (L - 1)), L), L)]
            u = jnp.sum(jnp.where(lane == (r & (L - 1)), uv, 0))
            nvis = (jnp.minimum(u, G) + L - 1) // L

            def radix():
                need = jnp.int32(budget)
                # Byte 0 (sign flipped so that the digits order as the keys).
                zero_hist()
                @plsc.parallel_loop(0, nvis, unroll=unroll)
                def _(i):
                    s = keys_v[pl.ds(i * L, L)]
                    plsc.addupdate_scatter(hist, [((s >> 24) & 255) ^ 128], jnp.ones((L,), jnp.int32),
                                           mask=s != INT_MIN)
                b, above, _ = find(need)
                hi = ((b ^ 128) << 24) >> 24
                need = need - above
                # Byte 1 over the keys with that top byte.
                zero_hist()
                @plsc.parallel_loop(0, nvis, unroll=unroll)
                def _(i):
                    s = keys_v[pl.ds(i * L, L)]
                    plsc.addupdate_scatter(hist, [(s >> 16) & 255], jnp.ones((L,), jnp.int32),
                                           mask=jnp.logical_and(s != INT_MIN, (s >> 24) == hi))
                b, above, _ = find(need)
                hi = (hi << 8) | b
                need = need - above

                # Compact the keys with this 16-bit prefix, with their groups.
                def compact(i, n):
                    s = keys_v[pl.ds(pl.multiple_of(i * L, L), L)]
                    m = jnp.logical_and(s != INT_MIN, (s >> 16) == hi)
                    plsc.store_compressed(cand_k.at[pl.ds(n, L)], s, mask=m)
                    plsc.store_compressed(cand_i.at[pl.ds(n, L)], i * L + lane, mask=m)
                    return n + jnp.sum(jnp.where(m, 1, 0))
                nc = lax.fori_loop(0, nvis, compact, jnp.int32(0))
                ncv = (nc + L - 1) // L
                cnt = jnp.int32(0)
                for shift in (8, 0):
                    zero_hist()
                    def scat(i, carry, shift=shift, hi=hi):
                        s = cand_k[pl.ds(pl.multiple_of(i * L, L), L)]
                        m = jnp.logical_and(i * L + lane < nc, (s >> (shift + 8)) == hi)
                        plsc.addupdate_scatter(hist, [(s >> shift) & 255], jnp.ones((L,), jnp.int32), mask=m)
                        return carry
                    lax.fori_loop(0, ncv, scat, None)
                    b, above, cnt = find(need)
                    hi = (hi << 8) | b
                    need = need - above
                # `cnt` candidates equal the k-th key; keep the `need` lowest groups.
                def cut_scan():
                    def body(i, c):
                        carry, cut = c
                        s = cand_k[pl.ds(pl.multiple_of(i * L, L), L)]
                        g = cand_i[pl.ds(pl.multiple_of(i * L, L), L)]
                        eq = jnp.logical_and(i * L + lane < nc, s == hi)
                        cs = plsc.cumsum(jnp.where(eq, 1, 0)) + carry
                        cand = jnp.max(jnp.where(jnp.logical_and(eq, cs <= need), g, -1))
                        return carry + jnp.sum(jnp.where(eq, 1, 0)), jnp.maximum(cut, cand)
                    return lax.fori_loop(0, ncv, body, (jnp.int32(0), jnp.int32(-1)))[1]
                cut = lax.cond(cnt > need, cut_scan, lambda: jnp.int32(G))
                return hi, cut

            over = u > budget
            kth, cut = lax.cond(over, radix, lambda: (jnp.int32(INT_MIN), jnp.int32(G)))

            # Words: lane l of block j builds word 8j + l from groups 32(8j + l) + b.
            nblk = (jnp.minimum(u, G - 1) + 256) // 256   # blocks holding visible groups or the own one
            @plsc.parallel_loop(0, nblk, unroll=2)
            def _(j):
                base = j * 256 + 32 * lane
                acc = jnp.zeros((L,), jnp.int32)
                for b in range(32):
                    g = base + b
                    s = plsc.load_gather(keys_v, [g])
                    take = jnp.logical_and(s != INT_MIN,
                                           jnp.logical_or(s > kth, jnp.logical_and(s == kth, g <= cut)))
                    chosen = jnp.logical_or(take, g == u)
                    acc = acc | jnp.where(chosen, jnp.int32(np.int32(np.uint32(1 << b))), 0)
                words[pl.ds(j * L, L)] = acc
            @plsc.parallel_loop(nblk, width // L)
            def _(j):
                words[pl.ds(j * L, L)] = jnp.zeros((L,), jnp.int32)
            pltpu.sync_copy(words, o_hbm.at[r])

    return k(keys, upper)
