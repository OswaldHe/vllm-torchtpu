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
import time, jax, jax.numpy as jnp
from jax import lax
x = jnp.ones((256, 1024, 1024), jnp.bfloat16); y = jnp.ones_like(x) * 2
@jax.jit
def f(x, y):
    def body(i, a):
        return a + y * a[0, 0, 0]  # reads a and y, writes a: no folding across iterations
    return lax.fori_loop(0, 10, body, x)
f(x, y).block_until_ready()
best = 1e9
for _ in range(5):
    t0 = time.perf_counter(); f(x, y).block_until_ready(); best = min(best, (time.perf_counter() - t0) / 10)
print(f"{3 * x.nbytes / 1e9:.2f} GB moved per pass, {best*1e6:.0f} us: {3 * x.nbytes / best / 1e12:.3f} TB/s")
