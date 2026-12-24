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
"""Does a vector subcore lower jnp.exp / division (for sigmoid)?"""
import jax, jax.numpy as jnp, numpy as np
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
from jax.experimental.pallas import tpu_sc as plsc
from vllm_torchtpu.kernels.sparse_core import core_map_helper
info = plsc.get_sparse_core_info()
L = info.num_lanes
print("lanes", L, "cores", info.num_cores, "subcores", info.num_subcores)
def kern(x_hbm, o_hbm, xv, ov):
    wid = lax.axis_index("subcore") * info.num_cores + lax.axis_index("core")
    @pl.when(wid == 0)
    def _():
        pltpu.sync_copy(x_hbm, xv)
        @pl.loop(0, xv.shape[0] // L)
        def _(i):
            v = xv[pl.ds(i * L, L)]
            ov[pl.ds(i * L, L)] = 1.0 / (1.0 + jnp.exp(-v))
        pltpu.sync_copy(ov, o_hbm)
x = jnp.asarray(np.random.default_rng(0).normal(size=512).astype(np.float32) * 4)
f = core_map_helper.kernel(kern, out_type=jax.ShapeDtypeStruct((512,), jnp.float32),
    mesh=plsc.VectorSubcoreMesh(core_axis_name="core", subcore_axis_name="subcore", num_cores=info.num_cores),
    scratch_types=[pltpu.VMEM((512,), jnp.float32), pltpu.VMEM((512,), jnp.float32)],
    compiler_params=pltpu.CompilerParams(needs_layout_passes=False), name="probe")
try:
    y = np.asarray(jax.jit(f)(x))
    ref = np.asarray(jax.nn.sigmoid(x))
    print("exp ok; max abs diff vs TC sigmoid", np.abs(y - ref).max(), "bit-equal", (y.view(np.int32) == ref.view(np.int32)).mean())
except Exception as e:
    print("FAILED", type(e).__name__, str(e)[:400])
