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
"""IndexPool prefill select of one 1024-token chunk at context CTX, the
SparseCores taking SHARE/16 of the blocks (0: TensorCore only).
Prints the TensorCore's busy time in the select's ops and the span from
the first select op to the words' merge. Usage: sel_sc.py CTX SHARE[,SHARE..]"""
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
pps = -(-34816 // PAGE)
S = 4
pool = jnp.asarray(rng.normal(size=(S * pps + 1, PAGE // 4, 128)), jnp.bfloat16)
meta = (jnp.asarray([ctx, 0, 0, 0], jnp.int32), jnp.arange(S * pps, dtype=jnp.int32),
        jnp.asarray([0, T, T, T, T], jnp.int32), jnp.asarray([0, 0, 1], jnp.int32))
q = jnp.asarray(rng.normal(size=(T, HEADS, 128)), jnp.bfloat16)
hw = jnp.asarray(rng.normal(size=(T, HEADS)), jnp.float32)
ref = None
for share in [int(x) for x in sys.argv[2].split(",")]:
    f = jax.jit(lambda q, meta: indexpool.select_groups(
        q, hw, pool, *meta, theta=10000.0, group_topk=512, verify_q_len=6,
        sparse_core_share=share))
    w = np.asarray(f(q, meta))
    if ref is None:
        ref = w
    same = bool((w == ref).all())
    d = f"{KIT}/sc2/prof/sel_sc_{ctx}_{share}"
    jax.profiler.start_trace(d)
    for _ in range(5):
        jax.block_until_ready(f(q, meta))
    jax.profiler.stop_trace()
    ev = [e for e in timeline.events(d) if e[0] == "/device:TPU:0"]
    mods = sorted((e for e in ev if e[1] == "XLA Modules"), key=lambda e: e[3])[-5:]
    ops = [e for e in ev if e[1] == "XLA Ops"]
    spans = [m[4] for m in mods]
    busy = [sum(e[4] for e in ops if m[3] <= e[3] < m[3] + m[4]) for m in mods]
    sel = {e[2] for e in ops if "indexpool" in e[2]}
    print(f"ctx {ctx} share {share}: TC busy {np.median(busy):.1f} us, span {np.median(spans):.1f} us, same={same}, ops={sorted(set(r[2] for r in sel))}", flush=True)
