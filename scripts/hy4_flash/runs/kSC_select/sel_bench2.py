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
"""select_groups with and without SparseCores: module time per call (12 calls per module), and equal words."""
import os, sys
sys.path.insert(0, __import__('os').path.dirname(__import__('os').path.abspath(__file__))); sys.path.insert(0, __import__('os').path.dirname(__import__('os').path.abspath(__file__)))
import jax, jax.numpy as jnp, numpy as np
from vllm_torchtpu.kernels.hy_v4_flash import indexpool
_argv, sys.argv = sys.argv, sys.argv[:1]
import ip_bench as ib, timeline
sys.argv = _argv
CALLS = 12
def run(S, lo, hi, topk, sc):
    tail, pool, keys, meta, stacks, q, hw = ib.inputs(S, lo, hi)
    @jax.jit
    def f(q, pool, meta):
        ws = []
        for i in range(CALLS):
            ws.append(indexpool.select_groups(q, hw, pool, *meta, theta=10000.0, group_topk=topk, sparse_core=sc)[:S])
            q = (q.astype(jnp.float32) * 1.001).astype(jnp.bfloat16)
        return jnp.stack(ws)
    out = jax.block_until_ready(f(q, pool, meta))
    d = f"/tmp/hy4_flash/sc/prof/selb_{S}_{lo}_{topk}_{int(sc)}"
    jax.profiler.start_trace(d)
    for _ in range(5): jax.block_until_ready(f(q, pool, meta))
    jax.profiler.stop_trace()
    ev = timeline.events(d)
    mods = [e[4] for e in ev if e[0] == "/device:TPU:0" and e[1] == "XLA Modules" and "f(" in e[2]]
    return np.asarray(out), float(np.median(mods)) / CALLS
for spec in sys.argv[1:]:
    S, lo, hi, topk = (int(x) for x in spec.split(","))
    a, ta = run(S, lo, hi, topk, False)
    b, tb = run(S, lo, hi, topk, True)
    print(f"S={S} ctx {lo}..{hi} group_topk {topk}: TC {ta:.1f} us/call, SC {tb:.1f} us/call, equal {bool((a == b).all())}", flush=True)
