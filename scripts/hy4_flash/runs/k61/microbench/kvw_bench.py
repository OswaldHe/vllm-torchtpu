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
"""mla_tensorcore_kv_write at decode shapes: S requests x 1 token, 42 calls chained."""
import os, sys, glob, json, time
import jax, jax.numpy as jnp, numpy as np
from vllm_torchtpu.kernels.mla import tensorcore_kv_write as kw
PAGE, PPS = 256, 8
def run(S, T, chunk, label):
    kw.CHUNK_TILES = chunk
    rng = np.random.default_rng(0)
    pages = S * PPS + 1
    seq_lens = rng.integers(300, PAGE * PPS, S).astype(np.int32)
    starts = np.arange(S + 1, dtype=np.int32)
    tables = rng.permutation(pages - 1)[: S * PPS].astype(np.int32)
    nope = jnp.zeros((pages, PAGE, 4, 128), jnp.uint8)
    rope = jnp.zeros((pages, PAGE // 4, 4, 128), jnp.uint8)
    kv_c = jnp.asarray(rng.standard_normal((T, 512)), jnp.bfloat16)
    k_pe = jnp.asarray(rng.standard_normal((T, 64)), jnp.bfloat16)
    sl = np.zeros(max(S, T), np.int32); sl[:S] = seq_lens
    st = np.full(max(S, T) + 1, S, np.int32); st[: S + 1] = starts
    tb = np.zeros(max(S, T) * PPS, np.int32); tb[: S * PPS] = tables
    meta = (jnp.asarray(sl), jnp.asarray(tb), jnp.asarray(st), jnp.asarray([0, S, S], jnp.int32))
    @jax.jit
    def f(nope, rope, kv_c, k_pe, *meta):
        for _ in range(42):
            nope, rope = kw.write_kv(nope, rope, kv_c, k_pe, *meta)
            kv_c = kv_c + 1
        return nope, rope
    out = jax.block_until_ready(f(nope, rope, kv_c, k_pe, *meta))
    d = f"/tmp/hy4_flash/it5/prof_kvw/{label}"
    jax.profiler.start_trace(d)
    for _ in range(5):
        out = jax.block_until_ready(f(nope, rope, kv_c, k_pe, *meta))
    jax.profiler.stop_trace()
    from xprof.convert import raw_to_tool_data as r
    pb = glob.glob(d + "/**/*.xplane.pb", recursive=True)
    data, _ = r.xspace_to_tool_data(pb, "framework_op_stats", {})
    tab = json.loads(data); tab = tab[0] if isinstance(tab, list) else tab
    cols = [c["id"] if isinstance(c, dict) else c for c in tab["cols"]]
    t = 0.0
    for row in tab["rows"]:
        rec = dict(zip(cols, [c["v"] if isinstance(c, dict) else c for c in row["c"]]))
        if rec.get("host_or_device") == "Device" and "kv_write" in rec["operation"] + rec.get("type", ""):
            t += rec["total_self_time"]
    print(f"{label:24s} S={S:3d} T={T:3d} chunk={chunk}: {t / 5 / 42:6.2f} us/call", flush=True)
    o = [np.asarray(x) for x in out]
    np.savez(f"/tmp/hy4_flash/it5/kvw_out_{label}.npz", *o)
    return o
ref = None
for spec in sys.argv[1:]:
    S, T, chunk = map(int, spec.split(","))
    o = run(S, T, chunk, f"s{S}_t{T}_c{chunk}_{os.environ.get('TAG', '')}")
    print("   same caches as first run of this shape:" , ref is None or (ref[0] == (S, T) and all(np.array_equal(a, b) for a, b in zip(ref[1], o))))
    if ref is None or ref[0] != (S, T):
        ref = ((S, T), o)
