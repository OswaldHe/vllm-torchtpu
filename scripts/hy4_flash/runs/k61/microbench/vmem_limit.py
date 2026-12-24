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
"""Does a kernel's requested scoped VMEM (vmem_limit_bytes) limit XLA's weight prefetch around it?
Chain of 24 layers: A(x) = x @ Wa_i.T in a kernel with limit L, then B = dense_matmul(y, Wb_i), all
weights distinct (9.4 MB each). Single chip."""
import functools, sys, time
import jax, jax.numpy as jnp, numpy as np
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
from vllm_torchtpu.kernels import dense_matmul as dm
NT = (((1,), (1,)), ((), ()))
def kern(x_ref, w_ref, o_ref, scratch):
    acc = lax.dot_general(x_ref[...], w_ref[...], NT, preferred_element_type=jnp.float32)
    # some VPU work so the kernel takes a few us
    for _ in range(8):
        acc = jnp.tanh(acc) * 1.01
    o_ref[...] = acc.astype(o_ref.dtype)
def a_op(x, w, limit_mib):
    vmem = pl.BlockSpec(memory_space=pltpu.VMEM)
    return pl.pallas_call(kern, out_shape=jax.ShapeDtypeStruct((x.shape[0], w.shape[0]), x.dtype),
        in_specs=[vmem, vmem], out_specs=vmem, scratch_shapes=[pltpu.VMEM((8, 128), jnp.float32)],
        compiler_params=pltpu.CompilerParams(vmem_limit_bytes=limit_mib * 2**20), name=f"a_{limit_mib}")(x, w)
N, T = 24, 16
D, K = 3072, 1536
keys = jax.random.split(jax.random.key(0), 2 * N + 1)
wa = [jax.random.normal(keys[i], (K, D), jnp.bfloat16) * 0.02 for i in range(N)]   # [1536, 3072]: x[T,3072] -> [T,1536]
wb = [jax.random.normal(keys[N + i], (D, K), jnp.bfloat16) * 0.02 for i in range(N)]  # [3072,1536]: [T,1536] -> [T,3072]
x = jax.random.normal(keys[-1], (T, D), jnp.bfloat16)
def make(limit):
    @jax.jit
    def f(x, wa, wb):
        for i in range(N):
            y = a_op(x, wa[i], limit)
            x = dm.dense_matmul(y, wb[i])
        return x
    return f
for limit in [int(a) for a in sys.argv[1:]]:
    f = make(limit)
    jax.block_until_ready(f(x, wa, wb))
    ts = []
    for _ in range(30):
        t0 = time.perf_counter(); jax.block_until_ready(f(x, wa, wb)); ts.append(time.perf_counter() - t0)
    hlo = f.lower(x, wa, wb).compile().as_text()
    starts = hlo.count("copy-start") + hlo.count("slice-start")
    print(f"limit {limit:3d} MiB: {1e6*np.median(ts)/N:6.1f} us/layer  async copies/slices {starts}", flush=True)
