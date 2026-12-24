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
import time, numpy as np, jax, jax.numpy as jnp
dev = jax.devices()[0]
for shape, dt in [((16, 769), jnp.bfloat16), ((64, 769), jnp.bfloat16), ((1024, 769), jnp.bfloat16), ((1024, 768), jnp.bfloat16), ((1024,), np.int32), ((2048, 769), jnp.bfloat16)]:
    times = []
    for i in range(30):
        a = np.ones(shape, dtype=dt)  # a fresh host buffer each time, as the server makes one per step
        t0 = time.perf_counter(); jax.device_put(a, dev).block_until_ready(); times.append((time.perf_counter() - t0) * 1e6)
    reuse = np.ones(shape, dtype=dt); rt = []
    for i in range(30):
        t0 = time.perf_counter(); jax.device_put(reuse, dev).block_until_ready(); rt.append((time.perf_counter() - t0) * 1e6)
    nb = int(np.prod(shape)) * np.dtype(dt).itemsize
    print(f"{str(shape):14s} {nb/1e6:6.2f} MB  fresh buffer median {np.median(times[5:]):7.1f} us  reused buffer median {np.median(rt[5:]):7.1f} us")
