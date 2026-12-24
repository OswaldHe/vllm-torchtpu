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
"""Layer = A (requests L MiB, small work) -> G (two 12.6 MB VMEM weights) -> D (dense_matmul, 9.4 MB weight)."""
import sys, time
import jax, jax.numpy as jnp, numpy as np
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
from vllm_torchtpu.kernels import dense_matmul as dm
NT = (((1,), (1,)), ((), ()))
def a_kern(x_ref, o_ref):
    v = x_ref[...].astype(jnp.float32)
    for _ in range(64):
        v = jnp.tanh(v) * 1.01
    o_ref[...] = v.astype(o_ref.dtype)
def a_op(x, limit):
    vmem = pl.BlockSpec(memory_space=pltpu.VMEM)
    return pl.pallas_call(a_kern, out_shape=jax.ShapeDtypeStruct(x.shape, x.dtype), in_specs=[vmem], out_specs=vmem,
        compiler_params=pltpu.CompilerParams(vmem_limit_bytes=limit * 2**20), name=f"a_{limit}")(x)
def g_kern(x_ref, wg_ref, wo_ref, o_ref):
    y = lax.dot_general(x_ref[...], wg_ref[...], NT, preferred_element_type=jnp.float32).astype(jnp.bfloat16)
    o_ref[...] = lax.dot_general(y, wo_ref[...], NT, preferred_element_type=jnp.float32).astype(o_ref.dtype)
def g_op(x, wg, wo):
    vmem = pl.BlockSpec(memory_space=pltpu.VMEM)
    return pl.pallas_call(g_kern, out_shape=jax.ShapeDtypeStruct(x.shape, x.dtype), in_specs=[vmem] * 3, out_specs=vmem,
        compiler_params=pltpu.CompilerParams(vmem_limit_bytes=48 * 2**20), name="g")(x, wg, wo)
N, T, D, H, K = 24, 16, 3072, 2048, 1536
ks = jax.random.split(jax.random.key(0), 3 * N + 1)
wg = [jax.random.normal(ks[i], (H, D), jnp.bfloat16) * 0.02 for i in range(N)]
wo = [jax.random.normal(ks[N + i], (D, H), jnp.bfloat16) * 0.02 for i in range(N)]
wd = [jax.random.normal(ks[2 * N + i], (D, D // 2 * 2), jnp.bfloat16)[:K] * 0.02 for i in range(N)]
x = jax.random.normal(ks[-1], (T, D), jnp.bfloat16)
def make(limit):
    @jax.jit
    def f(x, wg, wo, wd):
        for i in range(N):
            x = a_op(x, limit)
            x = g_op(x, wg[i], wo[i])
            y = dm.dense_matmul(x, wd[i])           # [T, 1536]
            x = jnp.concatenate([y, y], axis=1)
        return x
    return f
for limit in [int(a) for a in sys.argv[1:]]:
    f = make(limit)
    jax.block_until_ready(f(x, wg, wo, wd)); ts = []
    for _ in range(30):
        t0 = time.perf_counter(); jax.block_until_ready(f(x, wg, wo, wd)); ts.append(time.perf_counter() - t0)
    hlo = f.lower(x, wg, wo, wd).compile().as_text()
    print(f"limit {limit:3d} MiB: {1e6*np.median(ts)/N:6.1f} us/layer  copy-start {hlo.count('copy-start')} slice-start {hlo.count('slice-start')}", flush=True)
