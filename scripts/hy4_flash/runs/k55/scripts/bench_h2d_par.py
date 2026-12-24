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
import os, sys, time, numpy as np, jax, jax.numpy as jnp
dev = jax.devices()[0]
start = float(sys.argv[1]); rows = int(sys.argv[2])
for _ in range(5): jax.device_put(np.ones((rows, 769), jnp.bfloat16), dev).block_until_ready()
while time.time() < start: time.sleep(0.001)
times = []
for i in range(40):
    a = np.ones((rows, 769), dtype=jnp.bfloat16)
    t0 = time.perf_counter(); jax.device_put(a, dev).block_until_ready(); times.append((time.perf_counter() - t0) * 1e6)
print(f"chip {os.environ['TPU_VISIBLE_CHIPS']}: rows {rows} median {np.median(times):7.1f} us  p90 {np.percentile(times, 90):7.1f} us  max {max(times):7.1f}")
