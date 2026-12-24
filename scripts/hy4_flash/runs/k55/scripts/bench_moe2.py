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
import functools, time
import jax, jax.numpy as jnp, numpy as np
from jax import lax
from vllm_torchtpu.kernels.moe_dense_expert_w8 import dense_expert_moe_w8
H, I, E, K, REPS = 1536, 1536, 64, 16, 20
key = jax.random.PRNGKey(0)
w1 = (jax.random.normal(key, (E, H, 2 * I), jnp.float32) * 0.05).astype(jnp.float8_e4m3fn)
w2 = (jax.random.normal(key, (E, I, H), jnp.float32) * 0.05).astype(jnp.float8_e4m3fn)
s1 = jnp.ones((E, 1, 1, 2 * I), jnp.float32); s2 = jnp.ones((E, 1, 1, H), jnp.float32)
start = jnp.zeros((1,), jnp.int32)

@functools.partial(jax.jit, static_argnames=("gather",))
def loop(x, ids, w, live, gather=None):
    def body(i, acc):
        return acc + dense_expert_moe_w8(acc, ids, w, live, start, w1, w2, s1, s2, gather=gather) * 0
    return lax.fori_loop(0, REPS, body, x)

def timeit(ids):
    T = ids.shape[0]
    x = jax.random.normal(key, (T, H), jnp.float32).astype(jnp.bfloat16)
    w = jnp.full((T, K), 1.0 / K, jnp.float32); live = jnp.ones((T,), jnp.int32)
    ids = jnp.asarray(ids)
    loop(x, ids, w, live).block_until_ready()
    best = 1e9
    for _ in range(5):
        t0 = time.perf_counter(); loop(x, ids, w, live).block_until_ready()
        best = min(best, (time.perf_counter() - t0) / REPS * 1e6)
    return best

def active_ids(T, active, rng):
    ids = np.full((T, K), 10_000, np.int32)
    for t in range(T):
        chosen = rng.choice(active, size=min(K, active), replace=False)
        ids[t, : len(chosen)] = chosen
    return ids

per_expert = (H * 2 * I + I * H) + (2 * I + H) * 4
rng = np.random.default_rng(0)
for T, active in [(16, 1), (16, 2), (16, 4), (16, 8), (16, 16), (16, 32), (16, 64), (64, 32), (64, 64)]:
    us = timeit(active_ids(T, active, rng))
    print(f"T={T:5d} active={active:3d}  {us:8.1f} us  {us/active:6.2f} us/expert  {active*per_expert/(us*1e-6)/1e9:6.0f} GB/s")
for T in (1024, 2048):
    ids = np.stack([rng.choice(512, K, replace=False) for _ in range(T)]).astype(np.int32)
    local = len(np.unique(ids[ids < 64]))
    us = timeit(ids)
    print(f"T={T:5d} uniform 16-of-512 routes, {local} local experts, {(ids<64).sum()} local routes  {us:8.1f} us  {local*per_expert/(us*1e-6)/1e9:6.0f} GB/s")
