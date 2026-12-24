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
"""One SparseCore call gathers all 4 Engram layers' tiles at step start; heavier mock layers; where does XLA put call-done?"""
import sys, os
sys.path.insert(0, __import__('os').path.dirname(__import__('os').path.abspath(__file__)))
import jax, jax.numpy as jnp, numpy as np
from jax import lax
from vllm_torchtpu.kernels.hy_v4_flash import engram_gather as eg
import timeline, eg_lib
hbm, host = eg_lib.hbm, eg_lib.host
H, ROWS = 2, 10_000_000
rng = np.random.default_rng(0)
tiles_per = eg.num_tiles(ROWS)
# 8 host tables: 4 layers x 2 heads; the call gathers [T, 8] tiles.
tabs = [jax.device_put(rng.integers(0, 1 << 30, (8, tiles_per * 128), dtype=np.int32), host) for _ in range(4 * H)]
T = int(sys.argv[1]); DIM = 3072; MM = int(sys.argv[2])
mode = sys.argv[3]
ws = [jax.device_put(jax.random.normal(jax.random.key(i), (DIM, DIM), jnp.bfloat16) * 0.02, hbm) for i in range(6)]
x0 = jax.device_put(jax.random.normal(jax.random.key(9), (T, DIM), jnp.bfloat16), hbm)
rows = jax.device_put(rng.integers(0, ROWS, (T, 4 * H)).astype(np.int32), hbm)

def pick(tiles, r):  # tiles [T, h, 8, 128], r [T, h]
    h = r.shape[1]
    slot = r % eg.TILE_ROWS
    sub = tiles.reshape(-1, 128)
    sl = slot.reshape(-1, 1, 1)
    p = jnp.sum(jnp.where(lax.broadcasted_iota(jnp.int32, (1, 8, 1), 1) == sl // 2, tiles.reshape(-1, 8, 128), 0), axis=1)
    half = jnp.where((slot.reshape(-1) % 2 == 0)[:, None], p[:, :64], p[:, 64:])[:, :48]
    return lax.bitcast_convert_type(half, jnp.bfloat16).reshape(T, h * 96)

def model(x, rows, ws, tabs):
    t = rows // eg.TILE_ROWS
    if mode == "sc_all":
        tiles = eg_lib.sc_gather_tiles(t, tabs)           # one call, [T, 8, 8, 128]
        got = {L: (tiles[:, 2 * e:2 * e + 2], rows[:, 2 * e:2 * e + 2]) for e, L in enumerate((2, 12, 22, 32))}
    elif mode == "none":
        got = {}
    elif not mode.startswith("sc_late"):
        got = {}
        for e, L in enumerate((2, 12, 22, 32)):
            tt = t[:, 2 * e:2 * e + 2]
            g = eg_lib.sc_gather_tiles(tt, tabs[2 * e:2 * e + 2]) if mode == "sc_each" else eg._gather_tiles(tt, tabs[2 * e:2 * e + 2])
            got[L] = (g, rows[:, 2 * e:2 * e + 2])
    else:
        got = {}
    # sc_late[:K[:S]]: start K layers before the Engram layer, S calls (by head).
    parts = mode.split(":")
    K = int(parts[1]) if len(parts) > 1 else 1
    S = int(parts[2]) if len(parts) > 2 else 1
    late = {max(L - K, 0): e for e, L in enumerate((2, 12, 22, 32))}
    for layer in range(42):
        if mode.startswith("sc_late") and layer in late:
            e = late[layer]
            tt, _ = lax.optimization_barrier((t[:, 2 * e:2 * e + 2], x))
            if S == 1:
                g = eg_lib.sc_gather_tiles(tt, tabs[2 * e:2 * e + 2])
            else:
                g = jnp.concatenate([eg_lib.sc_gather_tiles(tt[:, h:h + 1], tabs[2 * e + h:2 * e + h + 1]) for h in range(2)], axis=1)
            got[(2, 12, 22, 32)[e]] = (g, rows[:, 2 * e:2 * e + 2])
        if layer in got:
            g = pick(*got[layer])
            x = x + jnp.pad(g, ((0, 0), (0, DIM - g.shape[1])))
        for m in range(MM):
            x = jnp.tanh((x @ ws[(layer + m) % 6]).astype(jnp.float32)).astype(jnp.bfloat16)
    return x

f = jax.jit(model, out_shardings=hbm)
out = f(x0, rows, ws, tabs)
d = f"/tmp/hy4_flash/sc/prof/ov2_{T}_{MM}_{mode}_{abs(hash(os.environ.get('LIBTPU_INIT_ARGS', ''))) % 1000}"
jax.profiler.start_trace(d)
for _ in range(3): jax.block_until_ready(f(x0, rows, ws, tabs))
jax.profiler.stop_trace()
ev = timeline.events(d)
mods = sorted([e for e in ev if e[0] == "/device:TPU:0" and e[1] == "XLA Modules"], key=lambda e: e[3])
m = mods[-1]
scm = sorted([e for e in ev if "SparseCore 0" in e[0] and e[1] == "Sparse Core Modules" and m[3] <= e[3] <= m[3] + m[4]], key=lambda e: e[3])
waits = sorted([e for e in ev if e[0] == "/device:TPU:0" and e[1] == "XLA Ops" and ("engram" in e[2] or "call-done" in e[2] or "offload_async_d" in e[2]) and m[3] <= e[3] <= m[3] + m[4] and e[4] > 1], key=lambda e: e[3])
print(f"T={T} MM={MM} {mode}: module {np.median([e[4] for e in mods]):.1f} us; SC kernels {[(round(e[3]-m[3]), round(e[4])) for e in scm]}; "
      f"TC waits/gathers {[(e[2][:20], round(e[3]-m[3]), round(e[4],1)) for e in waits]}", flush=True)
