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
"""SparseCore (scalar subcore) Engram tile gather vs the TensorCore kernel, standalone and overlapped."""
import functools, sys
sys.path.insert(0, __import__('os').path.dirname(__import__('os').path.abspath(__file__)))
import jax, jax.numpy as jnp, numpy as np
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
from jax.experimental.pallas import tpu_sc as plsc
from vllm_torchtpu.kernels.hy_v4_flash import engram_gather as eg
import timeline
NC = 2
dev = jax.devices()[0]
host = jax.sharding.SingleDeviceSharding(dev, memory_kind="pinned_host")
hbm = jax.sharding.SingleDeviceSharding(dev, memory_kind="device")
INFL = 16

def sc_gather_tiles(tiles, tables):
    """[T, H, 8, 128] tiles from H host tables [8, n*128], DMAs issued by the scalar subcores."""
    T, H = tiles.shape
    n = T * H
    per = -(-n // NC)
    per = -(-per // 8) * 8
    flat = jnp.pad(tiles.reshape(-1), (0, per * NC - n))
    mesh = plsc.ScalarSubcoreMesh(axis_name="core", num_cores=NC)
    import os
    ce = pl.CostEstimate(flops=0, transcendentals=0, bytes_accessed=int(os.environ.get("EG_CE_SCALE", "0")) * n * 4096) if os.environ.get("EG_CE_SCALE") else None
    @functools.partial(pl.kernel, out_type=jax.ShapeDtypeStruct((n, 8, 128), tables[0].dtype), mesh=mesh,
                       cost_estimate=ce,
                       scratch_types=[pltpu.SMEM((per,), jnp.int32), pltpu.SemaphoreType.DMA((INFL,))])
    def k(idx_hbm, *refs):
        tabs, out, idx, sems = refs[:H], refs[H], refs[H + 1], refs[H + 2]
        core = lax.axis_index("core")
        start = core * per
        count = jnp.clip(n - start, 0, per)
        pltpu.sync_copy(idx_hbm.at[pl.ds(start, per)], idx)
        def cp(j, h_static=None):
            item = start + j
            col = pl.multiple_of(idx[j] * 128, 128)
            # The item's head: items are token-major, head-minor.
            return [pltpu.make_async_copy(tabs[h].at[:, pl.ds(col, 128)], out.at[item], sems.at[j % INFL]) for h in range(H)]
        def go(j, fn):
            h = (start + j) % H
            for hh in range(H):
                @pl.when(h == hh)
                def _():
                    fn(cp(j)[hh])
        @pl.loop(0, count)
        def _(j):
            @pl.when(j >= INFL)
            def _():
                go(j - INFL, lambda c: c.wait())
            go(j, lambda c: c.start())
        @pl.loop(jnp.maximum(count - INFL, 0), count)
        def _(j):
            go(j, lambda c: c.wait())
    return k(flat, *tables).reshape(T, H, 8, 128)
