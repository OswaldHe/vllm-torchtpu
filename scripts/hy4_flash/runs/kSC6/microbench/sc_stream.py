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
"""iHC-like stream reduction on SparseCore vs TensorCore: y[t] = sum_i pre[t, i] * h[t, i] (f32).

h: [T, HC, D] f32, pre: [T, HC] f32 -> y: [T, D] f32. Memory-bound: reads T*HC*D*4 bytes.
SC: 32 vector subcores, each takes tokens w, w+32, ...; per token DMA HC rows of D into VMEM,
weighted sum in 8-lane vectors, DMA the row out. Reports device time and GB/s.
"""
import functools, sys
sys.path.insert(0, __import__('os').path.dirname(__import__('os').path.abspath(__file__)))
import jax, jax.numpy as jnp, numpy as np
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
from jax.experimental.pallas import tpu_sc as plsc
import timeline

T, HC, D = int(sys.argv[1]), 4, 3072
L, CORES, SUBS = 8, 2, 16
W = CORES * SUBS


def sc_mix(h, pre):
    mesh = plsc.VectorSubcoreMesh(core_axis_name="core", subcore_axis_name="subcore", num_cores=CORES)

    @functools.partial(
        pl.kernel,
        out_type=jax.ShapeDtypeStruct((T, D), jnp.float32),
        mesh=mesh,
        compiler_params=pltpu.CompilerParams(needs_layout_passes=False),
        scratch_types=[pltpu.VMEM((2, HC, D), jnp.float32), pltpu.VMEM((D,), jnp.float32),
                       pltpu.VMEM((T * HC + L,), jnp.float32), pltpu.SemaphoreType.DMA((2,))],
    )
    def k(h_hbm, p_hbm, o_hbm, hv, yv, pv, sems):
        wid = lax.axis_index("subcore") * CORES + lax.axis_index("core")
        pltpu.sync_copy(p_hbm, pv.at[pl.ds(0, T * HC)])
        lane = lax.iota(jnp.int32, L)
        mine = jnp.maximum(T - wid + W - 1, 0) // W

        def cp(t, slot):
            return pltpu.make_async_copy(h_hbm.at[t], hv.at[slot], sems.at[slot])

        @pl.when(mine > 0)
        def _():
            cp(wid, 0).start()

        @pl.loop(0, mine)
        def _(it):
            t = wid + it * W
            slot = it & 1

            @pl.when(it + 1 < mine)
            def _():
                cp(t + W, 1 - slot).start()
            cp(t, slot).wait()
            pvec = pv[pl.ds(pl.multiple_of(t * HC - (t * HC) % L, L), L)]
            off = (t * HC) % L
            w = [jnp.sum(jnp.where(lane == off + i, pvec, 0.0)) for i in range(HC)]

            @plsc.parallel_loop(0, D // L, unroll=8)
            def _(j):
                acc = jnp.zeros((L,), jnp.float32)
                for i in range(HC):
                    acc = acc + w[i] * hv[slot, i, pl.ds(j * L, L)]
                yv[pl.ds(j * L, L)] = acc
            pltpu.sync_copy(yv, o_hbm.at[t])

    return k(h, pre.reshape(-1))


def tc_mix(h, pre):
    return jnp.einsum("tid,ti->td", h, pre)


rng = np.random.default_rng(0)
h = jnp.asarray(rng.standard_normal((T, HC, D)), jnp.float32)
pre = jnp.asarray(rng.random((T, HC)), jnp.float32)
for name, fn in (("tc", tc_mix), ("sc", sc_mix)):
    f = jax.jit(fn)
    out = np.asarray(f(h, pre))
    ref = np.einsum("tid,ti->td", np.asarray(h), np.asarray(pre))
    ok = np.allclose(out, ref, rtol=1e-5, atol=1e-4)
    d = f"/tmp/hy4_flash/sc/prof/stream_{name}_{T}"
    jax.profiler.start_trace(d)
    for _ in range(5): jax.block_until_ready(f(h, pre))
    jax.profiler.stop_trace()
    ev = timeline.events(d)
    if name == "sc":
        r = timeline.sc_call_breakdown(d)
        t_us = r[0]
    else:
        ops = [e[4] for e in ev if e[0] == "/device:TPU:0" and e[1] == "XLA Ops" and "copy" not in e[2]]
        mods = [e[4] for e in ev if e[0] == "/device:TPU:0" and e[1] == "XLA Modules"]
        t_us = float(np.median(mods))
    gb = T * HC * D * 4 / 1e9
    print(f"T={T} {name}: ok {ok}, {t_us:.1f} us, {gb / (t_us * 1e-6):.0f} GB/s", flush=True)
