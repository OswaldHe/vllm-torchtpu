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
"""TC prefill select at context CTX for one request of 1024 tokens: full vs
scoring only (the radix and pack skipped as in runs/kSC_select/pf_split.py).
Usage: sel_split.py CTX"""
import os
KIT = os.environ.get("HY4_KIT") or os.path.abspath(
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "../..")
)
import sys
sys.path.insert(0, f"{KIT}/sc2/micro")
import jax, jax.numpy as jnp, numpy as np
from vllm_torchtpu.kernels.hy_v4_flash import indexpool
import timeline
PAGE, HEADS = 1024, 16
ctx, T = int(sys.argv[1]), 1024
rng = np.random.default_rng(0)
pps = -(-33792 // PAGE)
S = 4
pool = jnp.asarray(rng.normal(size=(S * pps + 1, PAGE // 4, 128)), jnp.bfloat16)
seq = np.asarray([ctx, 0, 0, 0], np.int32)
tables = np.arange(S * pps, dtype=np.int32)
meta = (jnp.asarray(seq), jnp.asarray(tables), jnp.asarray([0, T, T, T, T], jnp.int32), jnp.asarray([0, 0, 1], jnp.int32))
q = jnp.asarray(rng.normal(size=(T, HEADS, 128)), jnp.bfloat16)
hw = jnp.asarray(rng.normal(size=(T, HEADS)), jnp.float32)
orig = indexpool._select_words
def run(label):
    @jax.jit
    def f(q, meta):
        return indexpool.select_groups(q, hw, pool, *meta, theta=10000.0, group_topk=512, verify_q_len=6)
    jax.block_until_ready(f(q, meta))
    d = f"{KIT}/sc2/prof/sel_split_{ctx}_{label}"
    jax.profiler.start_trace(d)
    for _ in range(5): jax.block_until_ready(f(q, meta))
    jax.profiler.stop_trace()
    ev = timeline.events(d)
    ops = [e[4] for e in ev if e[0] == "/device:TPU:0" and e[1] == "XLA Ops" and "select_prefill" in e[2]]
    print(f"ctx {ctx} {label}: select_prefill {np.median(ops):.1f} us", flush=True)
run("full")
indexpool._select_words = lambda scores, upper, num_chunks, budget, width, select: orig(scores, upper, num_chunks, budget, width, select & False)
run("score_only")
