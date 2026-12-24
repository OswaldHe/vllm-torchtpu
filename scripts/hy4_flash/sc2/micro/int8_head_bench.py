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
"""Drafter lm_head shard: bf16 streamed matmul + argmax vs int8_top_tokens.

Usage: int8_head_bench.py ROWS[,..] [real]
`real` loads rank 0's shard of the checkpoint's lm_head (else random rows)."""
import os
KIT = os.environ.get("HY4_KIT") or os.path.abspath(
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "../..")
)
import glob
import sys

sys.path.insert(0, f"{KIT}/sc2/micro")
import jax, jax.numpy as jnp, numpy as np
import timeline
from vllm_torchtpu.kernels import dense_matmul, int8_top_tokens as itt

V, K, TP = 120832, 3072, 8
N = V // TP
rng = np.random.default_rng(0)
if len(sys.argv) > 2 and sys.argv[2] == "real":
    from safetensors import safe_open
    f = glob.glob(os.path.expanduser("~/.cache/huggingface/hub/models--tencent--Hy4-flash-FP8/snapshots/*/model-00065-of-00148.safetensors"))[0]
    with safe_open(f, "np") as s:
        sl = s.get_slice("lm_head.weight")
        w_np = sl[0:N]
    print("lm_head shard", w_np.shape, w_np.dtype)
    w = jnp.asarray(w_np, jnp.bfloat16)
else:
    w = jnp.asarray(rng.standard_normal((N, K)) * 0.02, jnp.bfloat16)
wq, ws = jax.jit(itt.quantize_rows)(w)
werr = float(jnp.max(jnp.abs(wq.astype(jnp.float32) * ws.T - w.astype(jnp.float32))))
print("weight max abs err", werr, "scale range", float(ws.min()), float(ws.max()))


def module_time(f, args, d):
    jax.block_until_ready(f(*args))
    jax.profiler.start_trace(d)
    for _ in range(8):
        jax.block_until_ready(f(*args))
    jax.profiler.stop_trace()
    ev = timeline.events(d)
    mods = sorted((e for e in ev if e[0] == "/device:TPU:0" and e[1] == "XLA Modules"), key=lambda e: e[3])
    return float(np.median([e[4] for e in mods[-6:]]))


bf16 = jax.jit(lambda x, w: (lambda l: (jnp.max(l, 1), jnp.argmax(l, 1)))(dense_matmul.streamed_dense_matmul(x, w)))
variants = {
    "int8x2": jax.jit(lambda x, q, s: itt.int8_top_tokens(x, q, s, split=True)),
    "int8x1": jax.jit(lambda x, q, s: itt.int8_top_tokens(x, q, s, split=False)),
    "int8x2_b1024": jax.jit(lambda x, q, s: itt.int8_top_tokens(x, q, s, split=True, block_rows=1024)),
    "int8x2_b4096": jax.jit(lambda x, q, s: itt.int8_top_tokens(x, q, s, split=True, block_rows=4096)),
}
for rows in [int(r) for r in sys.argv[1].split(",")]:
    # Hidden-like rows: unit RMS with a few large channels.
    x_np = rng.standard_normal((rows, K)).astype(np.float32)
    x_np[:, rng.choice(K, 8, replace=False)] *= 30.0
    x = jnp.asarray(x_np, jnp.bfloat16)
    ref_val, ref_idx = bf16(x, w)
    exact = jnp.asarray(x, jnp.float32) @ jnp.asarray(w, jnp.float32).T
    exact_idx = np.asarray(jnp.argmax(exact, 1))
    t_bf16 = module_time(bf16, (x, w), f"{KIT}/sc2/prof/ih_bf16_{rows}")
    line = [f"rows {rows}: bf16 {t_bf16:.1f} us (argmax vs f32 exact {np.mean(np.asarray(ref_idx) == exact_idx):.3f})"]
    for name, f in variants.items():
        val, idx = f(x, wq, ws)
        agree = np.mean(np.asarray(idx)[:, 0] == exact_idx)
        t = module_time(f, (x, wq, ws), f"{KIT}/sc2/prof/ih_{name}_{rows}")
        line.append(f"{name} {t:.1f} us (agree {agree:.3f})")
    print("; ".join(line), flush=True)
