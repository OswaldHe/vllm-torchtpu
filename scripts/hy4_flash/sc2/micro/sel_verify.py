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
"""TC IndexPool select (prefill path) device time: R requests with q_len Q each
at context CTX (the verify windows of DFly at R concurrency), or one request of
1024 tokens. Usage: sel_verify.py CTX R Q"""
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
ctx, R, Q = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
VR = int(sys.argv[4]) if len(sys.argv) > 4 else 0  # verify rows; 0: old prefill path
SH = int(sys.argv[5]) if len(sys.argv) > 5 else 0  # SparseCore share
rng = np.random.default_rng(0)
S = max(R, 4)
pps = -(-34816 // PAGE)
pages = S * pps + 1
pool = jnp.asarray(rng.normal(size=(pages, PAGE // 4, 128)), jnp.bfloat16)
T = R * Q
seq = np.zeros(S, np.int32); seq[:R] = ctx
tables = np.arange(S * pps, dtype=np.int32)
qsl = np.concatenate([np.arange(R + 1) * Q, np.full(S - R, T)]).astype(np.int32)
dist = np.asarray([0, R, R], np.int32)
meta = tuple(jnp.asarray(a) for a in (seq, tables, qsl, dist))
q = jnp.asarray(rng.normal(size=(T, HEADS, 128)), jnp.bfloat16)
hw = jnp.asarray(rng.normal(size=(T, HEADS)), jnp.float32)
@jax.jit
def f(q, hw, meta):
    return indexpool.select_groups(q, hw, pool, *meta, theta=10000.0, group_topk=512,
                                   **({"verify_q_len": Q, "verify_rows": VR} if VR else {}),
                                   sparse_core_share=SH, sparse_core_min_tokens=0)
jax.block_until_ready(f(q, hw, meta))
d = f"{KIT}/sc2/prof/selv_{ctx}_{R}_{Q}_{VR}_{SH}"
jax.profiler.start_trace(d)
for _ in range(5):
    jax.block_until_ready(f(q, hw, meta))
jax.profiler.stop_trace()
ev = timeline.events(d)
for k in ("select_prefill", "select_verify"):
    ops = [e[4] for e in ev if e[0] == "/device:TPU:0" and e[1] == "XLA Ops" and k in e[2]]
    print(f"ctx {ctx} R {R} Q {Q} VR {VR}: {k} {np.median(ops) if ops else float('nan'):.1f} us", flush=True)
mods = sorted((e for e in ev if e[0] == "/device:TPU:0" and e[1] == "XLA Modules"), key=lambda e: e[3])[-5:]
print(f"ctx {ctx} R {R} Q {Q} VR {VR} SH {SH}: module {np.median([m[4] for m in mods]):.1f} us", flush=True)
