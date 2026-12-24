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
"""The SparseCore select kernels v2-v6 on one harness: tieless random rows at ~8k context (2,048 visible groups,
budget 511), TC call-done wait = SparseCore launch + TEC time per call (median of 5 calls).

Usage: abl_versions.py VERSION ROWS[,ROWS...] [P_MAX]   (P_MAX: v4's largest subcore group per row)
"""
import os, sys
sys.path.insert(0, __import__('os').path.dirname(__import__('os').path.abspath(__file__))); sys.path.insert(0, __import__('os').path.dirname(__import__('os').path.abspath(__file__)))
import importlib
import jax, jax.numpy as jnp, numpy as np
import sc_select as S0, timeline

v = int(sys.argv[1])
ns = [int(x) for x in sys.argv[2].split(",")]
pmax = int(sys.argv[3]) if len(sys.argv) > 3 else 16
S = importlib.import_module(f"sc_select{v}")
budget, W = 511, 128
VIS = 2048
rng = np.random.default_rng(0)


def keys_of(sc, upper):
    k = S.sortable_np(sc.copy())
    g = np.arange(sc.shape[1])[None]
    return np.where(g < upper[:, None], k, S.INT_MIN).astype(np.int32)


for n in ns:
    if v <= 3:
        R, G = max(n, 8), 2048
        assert R == n, "v2/v3 take a multiple of 8 rows"
        sc = rng.standard_normal((R, G)).astype(np.float32) * 3
        if v == 2:
            sc = np.abs(sc)  # v2 reads the f32 bits as ints
        upper = np.full(R, G - 1, np.int32)
        if v == 2:
            f = jax.jit(lambda s, u: S.sc_select(s, u, budget=budget, width=W))
            args = (jnp.asarray(sc), jnp.asarray(upper))
            width = W
        else:
            f = jax.jit(lambda k, u: S.sc_select(k, u, budget=budget, width=W))
            args = (jnp.asarray(keys_of(sc, upper)), jnp.asarray(upper))
            width = W
        ref_sc, ref_up, rows = sc, upper, R
    else:
        R, Gc = 64, W * 32
        sc = rng.standard_normal((R, Gc)).astype(np.float32) * 3
        upper = rng.integers(VIS - 64, VIS + 1, R).astype(np.int32)
        kk = jnp.asarray(keys_of(sc, upper))
        if v == 4:
            f = jax.jit(lambda k, u, n: S.sc_select(k, u, n, budget=budget, width=W, p_max=pmax))
            args = (kk, jnp.asarray(upper), jnp.int32(n))
        else:
            f = jax.jit(lambda k, u, n: S.sc_select(k, jnp.concatenate([jnp.full((8,), n, jnp.int32), u]), budget=budget, width=W))
            args = (kk, jnp.asarray(upper), jnp.int32(n))
        width = W
        ref_sc, ref_up, rows = sc[:n], upper[:n], n
    out = np.asarray(f(*args))
    out = out.reshape(out.shape[0], -1)[:rows]
    ref = np.asarray(S0.reference(ref_sc, ref_up, budget, width)).reshape(rows, -1)
    bad = np.nonzero((out != ref).any(1))[0]
    d = f"/tmp/hy4_flash/sc/prof/abl_v{v}_{n}_{pmax}"
    jax.profiler.start_trace(d)
    for _ in range(5):
        jax.block_until_ready(f(*args))
    jax.profiler.stop_trace()
    wait, launch, busy = timeline.sc_call_breakdown(d)
    print(f"v{v} rows={n} pmax={pmax}: mismatched {bad[:8].tolist()}; TC wait {wait} us = launch {launch} + TEC {busy}", flush=True)
