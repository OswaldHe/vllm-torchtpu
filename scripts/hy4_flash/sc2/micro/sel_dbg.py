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
"""Verify select time with parts skipped (indexpool_dbg.py, DBG_SKIP env):
none / radix / pack / both. Usage: DBG_SKIP=... sel_dbg.py CTX R VR"""
import os
KIT = os.environ.get("HY4_KIT") or os.path.abspath(
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "../..")
)
import importlib.util, os, sys
sys.path.insert(0, f"{KIT}/sc2/micro")
import jax, jax.numpy as jnp, numpy as np
import timeline
MOD = os.environ.get("DBG_MOD", "indexpool_dbg")
spec = importlib.util.spec_from_file_location(MOD, f"{KIT}/sc2/micro/{MOD}.py")
mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
PAGE, HEADS, Q = 1024, 16, 6
ctx, R, VR = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
rng = np.random.default_rng(0)
S = max(R, 4)
pps = -(-34816 // PAGE)
pool = jnp.asarray(rng.normal(size=(S * pps + 1, PAGE // 4, 128)), jnp.bfloat16)
T = R * Q; Tp = -(-T // 16) * 16
seq = np.zeros(S, np.int32); seq[:R] = ctx
tables = rng.permutation(S * pps).astype(np.int32)
qsl = np.concatenate([np.arange(R + 1) * Q, np.full(S - R, T)]).astype(np.int32)
meta = tuple(jnp.asarray(a) for a in (seq, tables, qsl, np.asarray([0, R, R], np.int32)))
q = jnp.asarray(rng.normal(size=(Tp, HEADS, 128)), jnp.bfloat16)
hw = jnp.asarray(rng.normal(size=(Tp, HEADS)), jnp.float32)
f = jax.jit(lambda q, hw, meta: mod.select_groups(q, hw, pool, *meta, theta=10000.0, group_topk=512, verify_q_len=Q, verify_rows=VR))
jax.block_until_ready(f(q, hw, meta))
skip = os.environ.get("DBG_SKIP", "none")
d = f"{KIT}/sc2/prof/seld_{MOD}_{skip}_{ctx}_{R}_{VR}"
jax.profiler.start_trace(d)
for _ in range(5):
    jax.block_until_ready(f(q, hw, meta))
jax.profiler.stop_trace()
ops = [e[4] for e in timeline.events(d) if e[0] == "/device:TPU:0" and e[1] == "XLA Ops" and "select_verify" in e[2]]
print(f"{MOD} skip {skip:5s} ctx {ctx} R {R} VR {VR}: select_verify {np.median(ops):.1f} us", flush=True)
