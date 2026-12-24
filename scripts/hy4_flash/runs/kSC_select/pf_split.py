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
"""TC prefill select at 8k: total vs without the radix (keep-all pack), 1024 tokens of one request."""
import sys
sys.path.insert(0, __import__('os').path.dirname(__import__('os').path.abspath(__file__)))
import jax, jax.numpy as jnp, numpy as np
from vllm_torchtpu.kernels.hy_v4_flash import indexpool
import timeline
PAGE, HEADS = 1024, 16
rng = np.random.default_rng(0)
ctx, T = int(sys.argv[1]), 1024
pps = -(-ctx // PAGE) + 1
pool = jnp.asarray(rng.normal(size=(pps + 1, PAGE // 4, 128)), jnp.bfloat16)
meta = (jnp.asarray([ctx, 0, 0, 0], jnp.int32), jnp.asarray(np.concatenate([np.arange(pps), np.zeros(3 * pps, int)]), jnp.int32),
        jnp.asarray([0, T, T, T, T], jnp.int32), jnp.asarray([0, 1, 1], jnp.int32))
q = jnp.asarray(rng.normal(size=(T, HEADS, 128)), jnp.bfloat16)
hw = jnp.asarray(rng.normal(size=(T, HEADS)), jnp.float32)
orig = indexpool._select_words
def run(label):
    @jax.jit
    def f(q, meta):
        return indexpool.select_groups(q, hw, pool, *meta, theta=10000.0, group_topk=512, sparse_core=False)
    jax.block_until_ready(f(q, meta))
    d = f"/tmp/hy4_flash/sc/prof/pf_{ctx}_{label}"
    jax.profiler.start_trace(d)
    for _ in range(5): jax.block_until_ready(f(q, meta))
    jax.profiler.stop_trace()
    ev = timeline.events(d)
    ops = [e[4] for e in ev if e[0] == "/device:TPU:0" and e[1] == "XLA Ops" and "select_prefill" in e[2]]
    print(f"ctx {ctx} {label}: select_prefill {np.median(ops):.1f} us", flush=True)
run("full")
indexpool._select_words = lambda scores, upper, num_chunks, budget, width, select: orig(scores, upper, num_chunks, budget, width, select & False)
run("no_radix")
