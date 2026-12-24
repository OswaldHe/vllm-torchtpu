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
import functools
"""SC compaction + TC verify attention vs the full verify attention.
Usage: compact_bench.py R CTX[,..] SHARED [VARIANT/VARIANT..]
(SHARED of the 511 groups common to the window; VARIANT: compact_sc.SKIP items, comma-joined)"""
import sys
sys.path.insert(0, f"{KIT}/sc2/micro")
import jax, jax.numpy as jnp, numpy as np
from jax.experimental.pallas import tpu_sc as plsc
from vllm_torchtpu.kernels.hy_v4_flash import mla
import timeline, compact_sc
from vllm_torchtpu.kernels.hy_v4_flash import dsa_compact_sc
PAGE, Q, HEADS, BUDGET = 1024, 6, 4, 511
R, SHARED = int(sys.argv[1]), int(sys.argv[3])
VARIANTS = sys.argv[4].split("/") if len(sys.argv) > 4 else [""]
info = plsc.get_sparse_core_info()
rng = np.random.default_rng(0)


def batch(ctx):
    pps = -(-(ctx + 8) // PAGE)
    slots = R + 1
    pages = max(slots * pps + 1, 300)  # more than VMEM holds, like a served cache
    width = -(-(-(-pps * PAGE // 128)) // 128) * 128
    nope = jnp.asarray(rng.integers(0, 120, (pages, PAGE, 4, 128), dtype=np.uint8))
    rope = jnp.asarray(rng.integers(0, 120, (pages, PAGE // 4, 4, 128), dtype=np.uint8))
    seq = np.zeros(slots, np.int32); seq[:R] = ctx - rng.integers(0, 4, R)
    starts = np.zeros(slots + 1, np.int32)
    for i in range(R):
        starts[i + 1] = starts[i] + Q
    starts[R + 1:] = starts[R]
    T = -(-R * Q // 8) * 8 + 8
    tables = rng.permutation(pages - 1)[: slots * pps].astype(np.int32)
    bits = np.zeros((T, 1, width), np.uint32)
    unions = []
    for i in range(R):
        p0 = seq[i] - Q
        shared = rng.choice(p0 // 4, size=min(SHARED, p0 // 4), replace=False)
        u = set()
        for j in range(Q):
            pos = p0 + j
            rest = rng.choice(pos // 4, size=min(BUDGET - len(shared), pos // 4), replace=False)
            chosen = set(list(set(shared.tolist()) | set(rest.tolist()))[:BUDGET]) | {pos // 4}
            u |= chosen
            for c in chosen:
                bits[starts[i] + j, 0, c // 32] |= np.uint32(1 << (c % 32))
        unions.append(len(u))
    meta = [jnp.asarray(seq), jnp.asarray(tables), jnp.asarray(starts), jnp.asarray([0, R, R], jnp.int32)]
    return nope, rope, jnp.asarray(bits.view(np.int32)), meta, T, unions


def module_time(f, args, d):
    jax.block_until_ready(f(*args))
    jax.profiler.start_trace(d)
    for _ in range(5):
        jax.block_until_ready(f(*args))
    jax.profiler.stop_trace()
    ev = timeline.events(d)
    mods = sorted((e for e in ev if e[0] == "/device:TPU:0" and e[1] == "XLA Modules"), key=lambda e: e[3])
    m = mods[-1]
    ops = {}
    for e in ev:
        if e[0] == "/device:TPU:0" and e[1] == "XLA Ops" and m[3] <= e[3] < m[3] + m[4] and e[4] > 0.5:
            k = e[2].split(".")[0]
            ops[k] = ops.get(k, 0) + e[4]
    tec = [e[4] for e in ev if "SparseCore" in e[0] and e[1].startswith("TEC") and m[3] <= e[3] < m[3] + m[4]]
    return np.median([e[4] for e in mods[-5:]]), ops, max(tec) if tec else 0.0


for ctx in [int(c) for c in sys.argv[2].split(",")]:
    nope, rope, words, meta, T, unions = batch(ctx)
    q_nope = jnp.asarray(rng.standard_normal((T, HEADS, 512)) * 0.05, jnp.bfloat16)
    q_pe = jnp.asarray(rng.standard_normal((T, HEADS, 64)) * 0.05, jnp.bfloat16)
    sinks = jnp.zeros((HEADS, 5), jnp.float32)
    col = jnp.asarray([3], jnp.int32)

    def att(n, r, s, t, w, compact_verify=None):
        return mla.hy4_flash_mla(q_nope, q_pe, n, r, s, t, meta[2], meta[3], sinks, col, w,
                                 window=None, sm_scale=0.0625, verify_bq=8, compact_verify=compact_verify)

    full = jax.jit(lambda n, r, w: att(n, r, meta[0], meta[1], w))
    a = np.asarray(full(nope, rope, words), np.float32)[: R * Q]
    tf, _, _ = module_time(full, (nope, rope, words), f"{KIT}/sc2/prof/cfull_{R}_{ctx}_{SHARED}")
    for variant in VARIANTS:
        compact_sc.SKIP = set(filter(None, variant.split(",")))

        def comp(n, r, w):
            dsa_compact_sc._FIXED_BLOCKS = -10**6 if "force" in variant else 18
            stages = int(variant.split("s")[-1]) if "s" in variant.split("_")[-1] else 2
            cv = functools.partial(
                dsa_compact_sc.attend_compacted, words=w, seq_lens=meta[0], block_tables=meta[1],
                query_start_loc=meta[2], distribution=meta[3], cache_nope=n, cache_rope=r,
                verify_q_len=Q, bkv=512, stage_pages=64, stages=stages, sc_info=info)
            return att(n, r, meta[0], meta[1], w, compact_verify=cv)
        comp = jax.jit(comp)
        try:
            b = np.asarray(comp(nope, rope, words), np.float32)[: R * Q]
        except Exception as e:
            print(ctx, "FAILED", str(e)[:1500]); continue
        err = np.abs(a - b).max()
        rel = np.linalg.norm(a - b) / np.linalg.norm(a)
        bad = np.unique(np.nonzero(np.abs(a - b) > 0.05)[0])
        tc, ops, tec = module_time(comp, (nope, rope, words), f"{KIT}/sc2/prof/ccomp_{R}_{ctx}_{SHARED}_{variant}")
        print(f"[{variant}] R {R} ctx {ctx} shared {SHARED}: union {np.mean(unions):.0f}; max err {err:.2e} rel {rel:.2e} "
              f"bad rows {bad[:10].tolist()}; full {tf:.1f} us; compact {tc:.1f} us (SC TEC {tec:.1f}); "
              f"{[(k, round(v, 1)) for k, v in sorted(ops.items(), key=lambda kv: -kv[1])[:12]]}", flush=True)
