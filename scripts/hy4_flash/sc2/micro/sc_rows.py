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
"""SparseCore v6 select: TC call-done wait for R rows of VIS visible groups.
Usage: sc_rows.py VIS R[,R...]"""
import os
KIT = os.environ.get("HY4_KIT") or os.path.abspath(
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "../..")
)
import sys
sys.path.insert(0, f"{KIT}/sc2/micro")
import jax, jax.numpy as jnp, numpy as np
from jax.experimental.pallas import tpu_sc as plsc
import select_sc_v6 as S, timeline
VIS = int(sys.argv[1])
info = plsc.get_sparse_core_info()
budget = 511
Gk = -(-(VIS + 256) // 256) * 256
W = -(-(Gk // 32) // 128) * 128
rng = np.random.default_rng(0)
for R in [int(x) for x in sys.argv[2].split(",")]:
    sc = rng.standard_normal((R, Gk)).astype(np.float32) * 3
    bits = sc.view(np.int32)
    keys = np.where(bits < 0, bits ^ 0x7FFFFFFF, bits).astype(np.int32)
    g = np.arange(Gk)[None]
    upper = np.full(R, VIS, np.int32)
    keys = np.where(g < upper[:, None], keys, np.int32(-2**31)).view(np.float32)
    meta = np.concatenate([np.full(S.META_HEAD, R, np.int32), upper])
    f = jax.jit(lambda k, m: S.select_words(k, m, tokens=R, width=W, budget=budget, sc_info=info))
    args = (jnp.asarray(keys), jnp.asarray(meta))
    jax.block_until_ready(f(*args))
    d = f"{KIT}/sc2/prof/sc_rows_{VIS}_{R}"
    jax.profiler.start_trace(d)
    for _ in range(5):
        jax.block_until_ready(f(*args))
    jax.profiler.stop_trace()
    print(f"VIS {VIS} rows {R}: TC wait / launch / TEC = {timeline.sc_call_breakdown(d)}", flush=True)
