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
import sys
sys.path.insert(0, __import__('os').path.dirname(__import__('os').path.abspath(__file__))); sys.path.insert(0, __import__('os').path.dirname(__import__('os').path.abspath(__file__)))
import jax, jax.numpy as jnp, numpy as np
import sc_select as S0, sc_select6 as S, timeline
rng = np.random.default_rng(0)
R, W, budget = 64, 128, 511
Gc = W * 32
ctx = int(sys.argv[1]) if len(sys.argv) > 1 else 8192
ns = [int(x) for x in sys.argv[2].split(",")] if len(sys.argv) > 2 else [1, 2, 5, 16, 32, 64]
tieless = len(sys.argv) > 3
def keys_of(sc, upper):
    k = S.sortable_np(sc.copy())
    g = np.arange(sc.shape[1])[None]
    return np.where(g < upper[:, None], k, S.INT_MIN).astype(np.int32)
import os
PM = int(os.environ.get("P_MAX", 16)); SKIP = tuple(x for x in os.environ.get("SKIP", "").split(",") if x)
BU = int(os.environ.get("BU", 8)); SU = int(os.environ.get("SU", 4))
f = jax.jit(lambda k, u, n: S.sc_select(k, jnp.concatenate([jnp.full((8,), n, jnp.int32), u]), budget=budget, width=W, skip=SKIP, bit_unroll=BU, scan_unroll=SU))
for n in ns:
    sc = (rng.standard_normal((R, Gc)).astype(np.float32)) * 3
    upper = rng.integers(ctx // 4 - 64, ctx // 4 + 1, R).astype(np.int32)
    if not tieless:
        sc[:, 100:140] = 2.5
        sc[0, :] = 1.0
        sc[1, :] = 0.0; sc[1, 7:300] = 5.0
        sc[2] = -np.abs(sc[2])
        upper[3:6] = [600, 511, 300]
    kk = jnp.asarray(keys_of(sc, upper))
    out = np.asarray(f(kk, jnp.asarray(upper), n))[:n, 0]
    ref = S0.reference(sc[:n], upper[:n], budget, W)
    bad = np.nonzero((out != ref).any(1))[0]
    d = f"/tmp/hy4_flash/sc/prof/sel6_{n}_{ctx}_{int(tieless)}"
    jax.profiler.start_trace(d)
    for _ in range(5): jax.block_until_ready(f(kk, jnp.asarray(upper), n))
    jax.profiler.stop_trace()
    ev = timeline.events(d)
    done = [e[4] for e in ev if e[0] == "/device:TPU:0" and e[1] == "XLA Ops" and e[2].endswith("call-done")]
    scm = {}
    for e in ev:
        if "SparseCore" in e[0] and e[1] == "Sparse Core Modules": scm.setdefault(e[0][-14:], []).append(e[4])
    wait, launch, busy = timeline.sc_call_breakdown(d)
    print(f"bu={BU} su={SU} skip={SKIP} ctx={ctx} n={n}: mismatched rows {bad[:10].tolist()}; TC wait {wait} us = launch {launch} + TEC {busy}", flush=True)
