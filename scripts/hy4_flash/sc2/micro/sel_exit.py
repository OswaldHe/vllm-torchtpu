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
"""Verify select, a0c0b1a3's kernel vs the checkout's (early-exit radix): words
must match bit for bit; then device time of each. R requests with Q-token
chunks (default 6: verify windows in blocks of VR rows, VR 0 for the default;
other Q: the prefill path) at context CTX.
Usage: sel_exit.py CTX R VR [SEED] [Q]"""
import os
KIT = os.environ.get("HY4_KIT") or os.path.abspath(
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "../..")
)
import importlib.util
import sys
sys.path.insert(0, f"{KIT}/sc2/micro")
import jax, jax.numpy as jnp, numpy as np
spec = importlib.util.spec_from_file_location(
    "indexpool_old", f"{KIT}/sc2/micro/indexpool_a0c0b1a3.py")
old = importlib.util.module_from_spec(spec); spec.loader.exec_module(old)
import timeline
from vllm_torchtpu.kernels.hy_v4_flash import indexpool as new  # the checkout's (04ac55fd)
PAGE, HEADS = 1024, 16
ctx, R, VR = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
seed = int(sys.argv[4]) if len(sys.argv) > 4 else 0
Q = int(sys.argv[5]) if len(sys.argv) > 5 else 6
rng = np.random.default_rng(seed)
S = max(R, 4)
pps = -(-34816 // PAGE)
pages = S * pps + 1
pool = jnp.asarray(rng.normal(size=(pages, PAGE // 4, 128)), jnp.bfloat16)
T = R * Q
Tp = -(-T // 16) * 16
seq = np.zeros(S, np.int32); seq[:R] = ctx
tables = rng.permutation(S * pps).astype(np.int32)
qsl = np.concatenate([np.arange(R + 1) * Q, np.full(S - R, T)]).astype(np.int32)
dist = np.asarray([0, R, R], np.int32)
meta = tuple(jnp.asarray(a) for a in (seq, tables, qsl, dist))
q = jnp.asarray(rng.normal(size=(Tp, HEADS, 128)), jnp.bfloat16)
hw = jnp.asarray(rng.normal(size=(Tp, HEADS)), jnp.float32)
outs = {}
for name, mod in (("old", old), ("new", new)):
    f = jax.jit(lambda q, hw, meta, mod=mod: mod.select_groups(
        q, hw, pool, *meta, theta=10000.0, group_topk=512,
        **({"verify_q_len": Q} if Q == 6 else {}), **({"verify_rows": VR} if VR else {})))
    outs[name] = np.asarray(jax.block_until_ready(f(q, hw, meta)))[:T]
    d = f"{KIT}/sc2/prof/selx_{name}_{ctx}_{R}_{VR}_{Q}"
    jax.profiler.start_trace(d)
    for _ in range(5):
        jax.block_until_ready(f(q, hw, meta))
    jax.profiler.stop_trace()
    ev = timeline.events(d)
    kind = "select_verify" if Q == 6 else "select_prefill"
    ops = [e[4] for e in ev if e[0] == "/device:TPU:0" and e[1] == "XLA Ops" and kind in e[2]]
    print(f"{name} ctx {ctx} R {R} Q {Q} VR {VR}: {kind} {np.median(ops):.1f} us", flush=True)
same = np.array_equal(outs["old"], outs["new"])
bits = np.unpackbits(outs["old"].view(np.uint8)).sum() / T
print(f"words identical: {same} ({bits:.0f} groups a token)", flush=True)
