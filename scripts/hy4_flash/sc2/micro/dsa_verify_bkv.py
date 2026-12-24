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
"""Verify-window DSA attention (hy4_flash_mla, verify_bq 8) vs context length.
Usage: dsa_verify_bkv.py R CTX[,CTX..] BKV -> module time per call (us), verify KV blocks of BKV tokens."""
import os
KIT = os.environ.get("HY4_KIT") or os.path.abspath(
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "../..")
)
import sys
sys.path.insert(0, f"{KIT}/sc2/micro")
import jax, jax.numpy as jnp, numpy as np
from vllm_torchtpu.kernels.hy_v4_flash import mla
import timeline
PAGE, Q, HEADS, BUDGET = 1024, 6, 4, 511
R = int(sys.argv[1]); BKV = int(sys.argv[3])
rng = np.random.default_rng(0)
for ctx in [int(c) for c in sys.argv[2].split(",")]:
    pps = -(-(ctx + 8) // PAGE)
    slots = R + 1
    pages = slots * pps + 1
    width = -(-(-(-pps * PAGE // 128)) // 128) * 128
    nope = jnp.asarray(rng.integers(0, 120, (pages, PAGE, 4, 128), dtype=np.uint8))
    rope = jnp.asarray(rng.integers(0, 120, (pages, PAGE // 4, 4, 128), dtype=np.uint8))
    seq = np.zeros(slots, np.int32); seq[:R] = ctx
    starts = np.zeros(slots + 1, np.int32)
    for i in range(R):
        starts[i + 1] = starts[i] + Q
    starts[R + 1:] = starts[R]
    T = -(-R * Q // 8) * 8 + 8
    tables = rng.permutation(pages - 1)[: slots * pps].astype(np.int32)
    bits = np.zeros((T, 1, width), np.uint32)
    for i in range(R):
        for j in range(Q):
            pos = ctx - Q + j
            g = rng.choice(pos // 4, size=min(BUDGET, pos // 4), replace=False)
            for c in list(g) + [pos // 4]:
                bits[starts[i] + j, 0, c // 32] |= np.uint32(1 << (c % 32))
    words = jnp.asarray(bits.view(np.int32))
    meta = [jnp.asarray(seq), jnp.asarray(tables), jnp.asarray(starts), jnp.asarray([0, R, R], jnp.int32)]
    q_nope = jnp.asarray(rng.standard_normal((T, HEADS, 512)) * 0.05, jnp.bfloat16)
    q_pe = jnp.asarray(rng.standard_normal((T, HEADS, 64)) * 0.05, jnp.bfloat16)
    sinks = jnp.zeros((HEADS, 5), jnp.float32)
    f = jax.jit(lambda *a: mla.hy4_flash_mla(*a, window=None, sm_scale=0.0625, verify_bq=8, prefill_bkv=BKV))
    args = (q_nope, q_pe, nope, rope, *meta, sinks, jnp.asarray([3], jnp.int32), words)
    try:
        jax.block_until_ready(f(*args))
    except Exception as e:
        print(ctx, "FAILED", str(e)[:400]); continue
    d = f"{KIT}/sc2/prof/dsa_verify_{R}_{ctx}_b{BKV}"
    jax.profiler.start_trace(d)
    for _ in range(5):
        jax.block_until_ready(f(*args))
    jax.profiler.stop_trace()
    ev = [e for e in timeline.events(d) if e[0] == "/device:TPU:0" and e[1] == "XLA Ops" and "hy4_flash_mla" in e[2]]
    by = {}
    for e in ev:
        by.setdefault(e[2].split(".")[0], []).append(e[4])
    print(f"R {R} ctx {ctx} bkv {BKV}: " + ", ".join(f"{k} {np.median(v):.1f} us" for k, v in by.items()), flush=True)
