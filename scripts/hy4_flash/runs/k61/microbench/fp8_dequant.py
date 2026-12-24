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
"""Gate+o matmul pair per layer, T=16: bf16 weights vs FP8 weights dequantized in-kernel."""
import sys, time, functools
import jax, jax.numpy as jnp, numpy as np
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
from vllm_torchtpu.kernels import dense_matmul as dm
import os
MID = int(os.environ.get('MID', '0'))
NT = (((1,), (1,)), ((), ()))
B = 128
N, T, D, H = 24, 16, 3072, 2048
def dq(w, s, mode):
    if mode == "cvt":
        return w.astype(jnp.bfloat16)
    # w [R, K] fp8, s [R/128... rows given] expanded scale [1, K] f32 or bf16
    if mode == "f32":
        return (w.astype(jnp.float32) * s).astype(jnp.bfloat16)
    return w.astype(jnp.bfloat16) * s
def kern(x_ref, wg_ref, sg_ref, wo_ref, so_ref, o_ref, y_buf, *, mode, rows):
    x = x_ref[...]
    if mode == "bf16":
        y = lax.dot_general(x, wg_ref[...], NT, preferred_element_type=jnp.float32).astype(jnp.bfloat16)
        o_ref[...] = lax.dot_general(y, wo_ref[...], NT, preferred_element_type=jnp.float32).astype(o_ref.dtype)
        return
    if mode.startswith("kc"):
        kc = int(mode[2:])
        def mm(xv, w_ref, s_ref, rows_out, K, store):
            for i in range(rows_out // rows):
                acc = None
                for c in range(K // kc):
                    w = w_ref[i * rows:(i + 1) * rows, c * kc:(c + 1) * kc]
                    sc = jnp.concatenate([jnp.broadcast_to(s_ref[i * rows // B + j:i * rows // B + j + 1, c * kc:(c + 1) * kc], (B, kc)) for j in range(rows // B)], 0)
                    p = lax.dot_general(xv[:, c * kc:(c + 1) * kc], w.astype(jnp.bfloat16) * sc, NT, preferred_element_type=jnp.float32)
                    acc = p if acc is None else acc + p
                store(i, acc)
        def st_y(i, a): y_buf[:, i * rows:(i + 1) * rows] = a.astype(jnp.bfloat16)
        def st_o(i, a): o_ref[:, i * rows:(i + 1) * rows] = a.astype(o_ref.dtype)
        mm(x, wg_ref, sg_ref, H, D, st_y)
        mm(y_buf[...], wo_ref, so_ref, D, H, st_o)
        return
    for i in range(H // rows):
        w = wg_ref[i * rows:(i + 1) * rows, :]
        s = jnp.concatenate([jnp.broadcast_to(sg_ref[i * rows // B + j:i * rows // B + j + 1, :], (B, D)) for j in range(rows // B)], 0)
        y_buf[:, i * rows:(i + 1) * rows] = lax.dot_general(x, dq(w, s, mode), NT, preferred_element_type=jnp.float32).astype(jnp.bfloat16)
    y = y_buf[...]
    for i in range(D // rows):
        w = wo_ref[i * rows:(i + 1) * rows, :]
        s = jnp.concatenate([jnp.broadcast_to(so_ref[i * rows // B + j:i * rows // B + j + 1, :], (B, H)) for j in range(rows // B)], 0)
        o_ref[:, i * rows:(i + 1) * rows] = lax.dot_general(y, dq(w, s, mode), NT, preferred_element_type=jnp.float32).astype(o_ref.dtype)
def op(x, wg, sg, wo, so, mode, rows):
    vmem = pl.BlockSpec(memory_space=pltpu.VMEM)
    return pl.pallas_call(functools.partial(kern, mode=mode, rows=rows), out_shape=jax.ShapeDtypeStruct((T, D), jnp.bfloat16),
        in_specs=[vmem] * 5, out_specs=vmem, scratch_shapes=[pltpu.VMEM((T, H), jnp.bfloat16)],
        compiler_params=pltpu.CompilerParams(vmem_limit_bytes=48 * 2**20), name=f"g_{mode}")(x, wg, sg, wo, so)
def expand(s, K):  # [R/128, K/128] -> [R/128, K]
    return jnp.repeat(s, B, axis=1)[:, :K]
ks = jax.random.split(jax.random.key(0), 4 * N + 1)
def fp8w(k, shape):
    return jnp.clip(jax.random.normal(k, shape, jnp.float32) * 100, -440, 440).astype(jnp.float8_e4m3fn)
wg8 = [fp8w(ks[i], (H, D)) for i in range(N)]
wo8 = [fp8w(ks[N + i], (D, H)) for i in range(N)]
sg = [(jax.random.uniform(ks[2 * N + i], (H // B, D // B)) * 1e-3).astype(jnp.bfloat16) for i in range(N)]
so = [(jax.random.uniform(ks[3 * N + i], (D // B, H // B)) * 1e-3).astype(jnp.bfloat16) for i in range(N)]
def ref_dq(w, s):
    S = jnp.repeat(jnp.repeat(s.astype(jnp.float32), B, 0), B, 1)
    return (w.astype(jnp.float32) * S).astype(jnp.bfloat16)
wgb = [ref_dq(w, s) for w, s in zip(wg8, sg)]
wob = [ref_dq(w, s) for w, s in zip(wo8, so)]
sgf = [expand(s.astype(jnp.float32), D) for s in sg]; sof = [expand(s.astype(jnp.float32), H) for s in so]
sgh = [expand(s, D) for s in sg]; soh = [expand(s, H) for s in so]
wd = [jax.random.normal(jax.random.key(100 + i), (1536, D), jnp.bfloat16) * 0.02 for i in range(2 * N)]
dummy = jnp.zeros((8, 128), jnp.float32)
x = jax.random.normal(ks[-1], (T, D), jnp.bfloat16)
def make(mode, rows):
    @jax.jit
    def f(x, a, b, c, d):
        outs = []
        for i in range(N):
            x = op(x, a[i], b[i], c[i], d[i], mode, rows)
            outs.append(x)
            x = (x.astype(jnp.float32) * 0.05).astype(jnp.bfloat16)
            for m in range(MID):
                y = dm.dense_matmul(x, wd[(i * MID + m) % len(wd)])
                x = jnp.concatenate([y, y], axis=1) * 0.01
        return x, outs[0]
    return f
cfgs = {"cvt": (wg8, sgh, wo8, soh), "kc512": (wg8, sgh, wo8, soh), "kc1024": (wg8, sgh, wo8, soh), "kc256": (wg8, sgh, wo8, soh), "bf16": (wgb, [dummy] * N, wob, [dummy] * N), "f32": (wg8, sgf, wo8, sof), "bf16mul": (wg8, sgh, wo8, soh)}
first = {}
import os
PROF = os.environ.get('PROF')
for arg in sys.argv[1:]:
    mode, rows = arg.split(":"); rows = int(rows)
    f = make(mode, rows); a = cfgs[mode]
    out, o0 = jax.block_until_ready(f(x, *a)); ts = []
    for _ in range(30):
        t0 = time.perf_counter(); jax.block_until_ready(f(x, *a)); ts.append(time.perf_counter() - t0)
    first[arg] = np.asarray(o0.astype(jnp.float32))
    if PROF:
        import os
        d = f"{PROF}/{arg.replace(':', '_')}"
        jax.profiler.start_trace(d)
        for _ in range(5): jax.block_until_ready(f(x, *a))
        jax.profiler.stop_trace()
        from xprof.convert import raw_to_tool_data as r
        import glob, json
        pb = glob.glob(d + "/**/*.xplane.pb", recursive=True)
        data, _ = r.xspace_to_tool_data(pb, "framework_op_stats", {})
        rows = json.loads(data)
        tab = rows[0] if isinstance(rows, list) else rows
        cols = [c["id"] if isinstance(c, dict) else c for c in tab["cols"]]
        agg = {}
        for row in tab["rows"]:
            v = [c["v"] if isinstance(c, dict) else c for c in row["c"]]
            rec = dict(zip(cols, v))
            if rec.get("host_or_device") != "Device": continue
            k = rec["type"] + ":" + rec["operation"][:40]
            agg[k] = agg.get(k, 0) + rec["total_self_time"]
        for k, t in sorted(agg.items(), key=lambda kv: -kv[1])[:6]:
            print(f"     {k:50s} {t/5/N:7.2f} us/layer")
    same = np.array_equal(first[arg], first[sys.argv[1]])
    print(f"{arg:12s} {1e6*np.median(ts)/N:6.1f} us/layer   bit-equal to {sys.argv[1]}: {same}", flush=True)
