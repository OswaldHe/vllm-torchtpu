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
"""hy4_flash_mla decode at model shapes: old (HEAD) vs new (tree)."""
import os, sys, glob, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)) + "/kvw")
import jax, jax.numpy as jnp, numpy as np
import mla_old
from vllm_torchtpu.kernels.hy_v4_flash import mla as mla_new
from vllm_torchtpu.kernels.hy_v4_flash import indexpool
PAGE, CALLS = 1024, 12
def inputs(S, ctx_lo, ctx_hi, heads, dsa, seed=0):
    rng = np.random.default_rng(seed)
    pps = -(-ctx_hi // PAGE) + 1
    pages = S * pps + 1
    seq_lens = rng.integers(ctx_lo, ctx_hi, S).astype(np.int32)
    tables = rng.permutation(pages - 1)[: S * pps].astype(np.int32)
    b = rng.integers(0, 0x7E, (pages, PAGE, 512), dtype=np.uint8) | (rng.integers(0, 2, (pages, PAGE, 512), dtype=np.uint8) << 7)
    nope = jnp.asarray(b.reshape(pages, PAGE, 4, 128))
    r = rng.integers(0, 0x7E, (pages, PAGE // 4, 4, 128), dtype=np.uint8)
    rope = jnp.asarray(r)
    T = S
    qn = jnp.asarray(rng.standard_normal((T, heads, 512)) * 0.05, jnp.bfloat16)
    qp = jnp.asarray(rng.standard_normal((T, heads, 64)) * 0.05, jnp.bfloat16)
    meta = (jnp.asarray(seq_lens), jnp.asarray(tables), jnp.asarray(np.arange(S + 1, dtype=np.int32)), jnp.asarray([S, S, S], jnp.int32))
    sinks = jnp.asarray(rng.standard_normal((heads, 3)), jnp.float32); col = jnp.asarray([1], jnp.int32)
    words = None
    if dsa:
        width = indexpool.mask_words(pps * PAGE // 4)
        bits = np.zeros((T, 1, width * 32 // 32), np.uint32)
        for t in range(T):
            ng = seq_lens[t] // 4
            chosen = rng.permutation(ng)[:512] if ng > 512 else np.arange(ng)
            chosen = np.union1d(chosen, [ng])
            for c in chosen:
                bits[t, 0, c // 32] |= np.uint32(1 << (c % 32))
        words = jnp.asarray(bits.view(np.int32))
    return (qn, qp, nope, rope, *meta, sinks, col, words)
def bench(mod, args, window, label):
    @jax.jit
    def f(*a):
        qn = a[0]; outs = []
        for _ in range(CALLS):
            o = mod.hy4_flash_mla(qn, *a[1:], window=window, sm_scale=0.0625)
            qn = (qn + o[:, :, :512] * 1e-3).astype(jnp.bfloat16)
            outs.append(o)
        return outs[0], qn
    out = jax.block_until_ready(f(*args))
    d = f"/tmp/hy4_flash/it5/prof_mla/{label}"
    jax.profiler.start_trace(d)
    for _ in range(5):
        jax.block_until_ready(f(*args))
    jax.profiler.stop_trace()
    from xprof.convert import raw_to_tool_data as r
    pb = glob.glob(d + "/**/*.xplane.pb", recursive=True)
    data, _ = r.xspace_to_tool_data(pb, "framework_op_stats", {})
    tab = json.loads(data); tab = tab[0] if isinstance(tab, list) else tab
    cols = [c["id"] if isinstance(c, dict) else c for c in tab["cols"]]
    t = {}
    for row in tab["rows"]:
        rec = dict(zip(cols, [c["v"] if isinstance(c, dict) else c for c in row["c"]]))
        if rec.get("host_or_device") == "Device" and "hy4_flash_mla" in rec["operation"]:
            k = "decode" if "decode" in rec["operation"] else "prefill"
            t[k] = t.get(k, 0) + rec["total_self_time"] / 5 / CALLS
    return out, t
for spec in sys.argv[1:]:
    S, lo, hi, kind = spec.split(","); S, lo, hi = int(S), int(lo), int(hi)
    dsa = kind == "dsa"; heads = 4 if dsa else 8; window = None if dsa else 512
    args = inputs(S, lo, hi, heads, dsa)
    o_old, t_old = bench(mla_old, args, window, f"{spec}_old")
    o_new, t_new = bench(mla_new, args, window, f"{spec}_new")
    same = all(np.array_equal(np.asarray(a), np.asarray(b)) for a, b in zip(o_old, o_new))
    print(f"{spec:22s} decode {t_old.get('decode',0):7.2f} -> {t_new.get('decode',0):7.2f} us/call   empty prefill {t_old.get('prefill',0):5.2f} -> {t_new.get('prefill',0):5.2f}   bit-equal {same}", flush=True)
