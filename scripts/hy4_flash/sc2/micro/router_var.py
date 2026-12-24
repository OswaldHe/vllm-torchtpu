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
import router_sc, timeline
info = plsc.get_sparse_core_info()
rng = np.random.default_rng(0)
bias = jnp.asarray(rng.normal(size=(42, 512)).astype(np.float32) * 0.01)
index = jnp.asarray([7], jnp.int32)
logits = jnp.asarray(rng.normal(size=(8, 512)).astype(np.float32))
for v in ["", "nosig", "noradix", "norank", "nosig,noradix,norank"]:
    router_sc.VARIANT = set(filter(None, v.split(",")))
    f = jax.jit(lambda l: router_sc.sigmoid_topk_router_sc(l, bias, index, topk=16, renormalize=True, scale=3.998, sc_info=info))
    jax.block_until_ready(f(logits))
    d = f"{KIT}/sc2/prof/router_var_{v.replace(',', '_') or 'full'}"
    jax.profiler.start_trace(d)
    for _ in range(5): jax.block_until_ready(f(logits))
    jax.profiler.stop_trace()
    print(v or "full", "TC wait / launch / TEC:", timeline.sc_call_breakdown(d), flush=True)
