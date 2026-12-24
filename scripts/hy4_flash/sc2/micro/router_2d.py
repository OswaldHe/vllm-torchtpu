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
bias = jnp.asarray(rng.normal(size=(42, 512)).astype(np.float32) * 0.01)
index = jnp.asarray([7], jnp.int32)
router_sc.VARIANT = {"2d"}
for T in (8, 48):
    logits = jnp.asarray(rng.normal(size=(T, 512)).astype(np.float32))
    f = jax.jit(lambda l: router_sc.sigmoid_topk_router_sc(l, bias, index, topk=16, renormalize=True, scale=3.998, sc_info=info))
    try:
        w, i = map(np.asarray, f(logits))
    except Exception as e:
        print("2d FAILED", str(e)[:300]); break
    wt, it = map(np.asarray, tc.sigmoid_topk_router(logits, bias, index, topk=16, renormalize=True, scale=3.998))
    d = f"{KIT}/sc2/prof/router_2d_{T}"
    jax.profiler.start_trace(d)
    for _ in range(5): jax.block_until_ready(f(logits))
    jax.profiler.stop_trace()
    ev = [e for e in timeline.events(d) if e[0] == "/device:TPU:0"]
    mods = sorted((e for e in ev if e[1] == "XLA Modules"), key=lambda e: e[3])[-1]
    tcops = [(e[2], round(e[4], 1)) for e in ev if e[1] == "XLA Ops" and mods[3] <= e[3] < mods[3] + mods[4] and e[4] > 0.2]
    print(f"T {T}: ids eq {(i == it).all()}, w maxdiff {np.abs(w - wt).max():.1e}; module {mods[4]:.1f} us; breakdown {timeline.sc_call_breakdown(d)}; TC ops {tcops}", flush=True)
