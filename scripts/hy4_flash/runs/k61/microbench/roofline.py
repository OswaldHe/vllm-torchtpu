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
"""Per-chip HBM bytes per decode step for Hy4-Flash on v6e-8 (TP8 attention, EP8 experts)."""
MB = 1e6
BW = 1.64e12  # v6e HBM bytes/s (spec)
bf16 = 2
# Attention (dense FP8 linears dequantized to bf16 at load; q_a/kv_a replicated)
def attn(heads_total, idx=False):
    h = heads_total // 8
    b = 1024 * 3072 * bf16 + 576 * 3072 * bf16          # q_a, kv_a (replicated)
    b += h * 256 * 1024 * bf16                          # q_b (TP)
    b += h * 448 * 512 * bf16                           # kv_b absorbed W_UK/W_UV (TP)
    b += 2 * h * 256 * 3072 * bf16                      # gate, o_proj (TP)
    if idx:
        b += 2048 * 1024 * bf16 + 128 * 3072 * bf16 + 16 * 3072 * bf16  # indexer projections
    return b
swa, dsa = attn(64), attn(32, idx=True)
attn_total = 30 * swa + 12 * dsa
moe_layer_fixed = 512 * 3072 * bf16 + 2 * 1536 * 3072 * bf16 + 3 * 1536 * 3072 * bf16 / 8
expert = 3072 * 1536 + 1536 * 1536  # FP8 bytes
def moe(experts_per_rank):
    return 41 * (moe_layer_fixed + experts_per_rank * expert)
dense0 = 3 * 13824 * 3072 * bf16 / 8
lm_head = 120832 * 3072 * bf16 / 8
rows = [("attention (30 SWA + 12 DSA)", attn_total), ("MoE fixed (router, latent proj, shared)", 41 * moe_layer_fixed),
        ("experts, c1 (~2/rank avg, 3 busiest)", 41 * 3 * expert), ("dense layer 0", dense0), ("LM head", lm_head)]
tot = sum(b for _, b in rows)
for n, b in rows:
    print(f"{n:42s} {b/MB:8.0f} MB  {b/BW*1e6:7.0f} us")
print(f"{'total c1':42s} {tot/MB:8.0f} MB  {tot/BW*1e6:7.0f} us")
print(f"per-layer SWA attn {swa/MB:.1f} MB, DSA {dsa/MB:.1f} MB, MoE fixed {moe_layer_fixed/MB:.1f} MB, expert {expert/MB:.2f} MB")
# c64: experts touched per rank ~ placement-dependent; measured MoE kernel ~190 us/layer
for touched in (38, 56, 64):
    t = tot - 41 * 3 * expert + 41 * touched * expert
    print(f"c64 weights with {touched} experts/rank: {t/MB:.0f} MB -> {t/BW*1e3:.2f} ms")
