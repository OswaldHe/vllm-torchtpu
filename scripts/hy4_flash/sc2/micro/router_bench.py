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
"""SC router prototype vs the TC kernel: exactness and latency. Usage: router_bench.py T[,T..]"""
import os
KIT = os.environ.get("HY4_KIT") or os.path.abspath(
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "../..")
)
import sys
sys.path.insert(0, f"{KIT}/sc2/micro")
import jax, jax.numpy as jnp, numpy as np
from jax.experimental.pallas import tpu_sc as plsc
from vllm_torchtpu.kernels import sigmoid_topk_router as tc
import router_sc, timeline
info = plsc.get_sparse_core_info()
rng = np.random.default_rng(0)
L, E, K = 42, 512, 16
bias = jnp.asarray(rng.normal(size=(L, E)).astype(np.float32) * 0.01)
index = jnp.asarray([7], jnp.int32)
for T in [int(x) for x in sys.argv[1].split(",")]:
    logits = rng.normal(size=(T, E)).astype(np.float32) * 2
    logits[0, 100:140] = logits[0, 5]  # ties
    logits = jnp.asarray(logits)
    ftc = jax.jit(lambda l: tc.sigmoid_topk_router(l, bias, index, topk=K, renormalize=True, scale=3.998))
    fsc = jax.jit(lambda l: router_sc.sigmoid_topk_router_sc(l, bias, index, topk=K, renormalize=True, scale=3.998, sc_info=info))
    wt, it = map(np.asarray, ftc(logits))
    ws, is_ = map(np.asarray, fsc(logits))
    ids_ok = (it == is_).all()
    wbits = (wt.view(np.int32) == ws.view(np.int32)).mean()
    wdiff = np.abs(wt - ws).max()
    res = {}
    for name, f in (("tc", ftc), ("sc", fsc)):
        jax.block_until_ready(f(logits))
        d = f"{KIT}/sc2/prof/router_{name}_{T}"
        jax.profiler.start_trace(d)
        for _ in range(5):
            jax.block_until_ready(f(logits))
        jax.profiler.stop_trace()
        ev = [e for e in timeline.events(d) if e[0] == "/device:TPU:0" and e[1] == "XLA Modules"]
        res[name] = np.median(sorted(e[4] for e in ev)[-5:])
    print(f"T {T}: ids equal {ids_ok}, weight bits equal {wbits:.3f} (max diff {wdiff:.2e}); module tc {res['tc']:.1f} us, sc {res['sc']:.1f} us", flush=True)
