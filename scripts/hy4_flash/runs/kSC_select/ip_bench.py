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
import os, sys, glob, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)) + "/kvw")
import jax, jax.numpy as jnp, numpy as np
import indexpool_old
from vllm_torchtpu.kernels.hy_v4_flash import indexpool as indexpool_new
PAGE, CALLS, HEADS, STACK = 1024, 12, 16, 4
def inputs(S, lo, hi, seed=0):
    rng = np.random.default_rng(seed)
    pps = -(-hi // PAGE) + 1
    pages = S * pps + 1
    seq_lens = rng.integers(lo, hi, S).astype(np.int32)
    tables = rng.permutation(pages - 1)[: S * pps].astype(np.int32)
    meta = (jnp.asarray(seq_lens), jnp.asarray(tables), jnp.asarray(np.arange(S + 1, dtype=np.int32)), jnp.asarray([S, S, S], jnp.int32))
    tail = jnp.asarray(rng.normal(size=(pages, indexpool_new.TAIL_ROWS, 128)), jnp.float32)
    pool = jnp.asarray(rng.normal(size=(pages, PAGE // 4, 128)), jnp.bfloat16)
    keys = jnp.asarray(rng.normal(size=(S, 128)), jnp.bfloat16)
    stacks = (jnp.asarray(rng.normal(size=(STACK, 128, 128)) * 0.1, jnp.float32), jnp.asarray(rng.normal(size=(STACK, 128, 128)) * 0.1, jnp.float32),
              jnp.asarray(rng.normal(size=(STACK, 4, 128)), jnp.float32), jnp.asarray(rng.normal(size=(STACK, 128)), jnp.float32), jnp.asarray([0, 1, 2, 3], jnp.int32))
    q = jnp.asarray(rng.normal(size=(S, HEADS, 128)), jnp.bfloat16)
    hw = jnp.asarray(rng.normal(size=(S, HEADS)), jnp.float32)
    return tail, pool, keys, meta, stacks, q, hw
def prof(f, args, label):
    out = jax.block_until_ready(f(*args))
    d = f"/tmp/hy4_flash/it5/prof_ip/{label}"
    jax.profiler.start_trace(d)
    for _ in range(5): jax.block_until_ready(f(*args))
    jax.profiler.stop_trace()
    from xprof.convert import raw_to_tool_data as r
    pb = glob.glob(d + "/**/*.xplane.pb", recursive=True)
    data, _ = r.xspace_to_tool_data(pb, "framework_op_stats", {})
    tab = json.loads(data); tab = tab[0] if isinstance(tab, list) else tab
    cols = [c["id"] if isinstance(c, dict) else c for c in tab["cols"]]
    t = {}
    for row in tab["rows"]:
        rec = dict(zip(cols, [c["v"] if isinstance(c, dict) else c for c in row["c"]]))
        if rec.get("host_or_device") == "Device" and "indexpool" in rec["operation"]:
            k = rec["operation"].split("/")[-2] if "/" in rec["operation"] else rec["operation"]
            k = "update" if "update" in rec["operation"] else ("select_decode" if "decode" in rec["operation"] else "select_prefill")
            t[k] = t.get(k, 0) + rec["total_self_time"] / 5 / CALLS
    return out, t
def run(mod, a, label):
    tail, pool, keys, meta, stacks, q, hw = a
    @jax.jit
    def f(tail, pool, keys, q):
        words = []
        for _ in range(CALLS):
            tail, pool = mod.update_pool(tail, pool, keys, *meta, *stacks, theta=10000.0, eps=1e-6)
            w = mod.select_groups(q, hw, pool, *meta, theta=10000.0, group_topk=512)
            words.append(w)
            keys = (keys.astype(jnp.float32) * 0.5).astype(jnp.bfloat16)
        return tail, pool, words[-1]
    return prof(f, (tail, pool, keys, q), label)
for spec in sys.argv[1:]:
    S, lo, hi = map(int, spec.split(","))
    a = inputs(S, lo, hi)
    o1, t1 = run(indexpool_old, a, spec + "_old")
    o2, t2 = run(indexpool_new, a, spec + "_new")
    same = all(np.array_equal(np.asarray(x), np.asarray(y)) for x, y in zip(o1, o2))
    print(spec, " ".join(f"{k} {t1.get(k,0):6.2f} -> {t2.get(k,0):6.2f} us" for k in sorted(t1)), " bit-equal", same, flush=True)
