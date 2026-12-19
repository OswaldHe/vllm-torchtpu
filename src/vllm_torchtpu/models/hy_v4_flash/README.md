# Tencent Hy4-Flash (`hy_v4_flash`)

Self-contained TPU model directory for the text backbone of
[`tencent/Hy4-flash-FP8`](https://huggingface.co/tencent/Hy4-flash-FP8)
(`HYV4FlashForConditionalGeneration`, `model_type` `hy_v4_flash`), ported
from upstream vLLM's CUDA-only `vllm/models/hy_v4_flash`.

- **Support tier**: `Experimental`
- **Modalities**: text only. The vision tower (`vit.*`) and the DFly draft
  layers (`model.dfly_layers.*`) in the checkpoint are skipped.

## Directory Layout

- `config.py`: `HYV4FlashConfig`, the checkpoint's top-level config (vLLM
  0.34 has no `hy_v4_flash` config), registered with transformers by a
  `plugin_load` patch.
- `entry.py`: `TPUHYV4FlashConfig`, the import-clean config hook, which turns
  off prefix caching, rejects unsupported parallelism, pins each worker's
  threads to its chip's NUMA node (`tpu_cpu_pinning`), requires the
  TensorCore sparse-MLA cache layout the kernels below read, and warns when
  the routed experts run without the faster MoE settings of the serving
  command.
- `attention.py`: gated MLA with learnable sinks on every layer.
  Sliding-window layers attend to their last 512 positions, DSA layers to the
  positions IndexPool selects (top-511 groups of 4 plus the unfinished tail).
  Each head's sink logit joins the softmax denominator.
- `engram.py`: hashed n-gram embeddings. The four ~32 GB tables stay in host
  memory, split across TP ranks by hash head, each rank's share on its chip's
  NUMA node; `hooks.py` hashes each step's tokens on the host and copies the
  gathered rows to the device.
- `model.py`: iHC residual streams (4), dense layer 0, latent MoE layers
  (512 experts, top-16, clamped SwiGLU, shared expert), weight loading. Each
  layer hands its MLP output and post gates to the next layer's iHC mix.
- `all_reduce.py`: the model's TP all-reduce: every bf16 all-reduce runs a
  Pallas kernel picked by size (two-shot, one-shot or ring).
- `hooks.py`: runner hooks (`ModelHooks`): Engram host inputs, IndexPool
  cache allocation, and the parameter banks.
- `param_bank.py`: after loading, stacks each small per-layer tensor (norm
  weights, gates, sinks, routing biases) into one buffer per name, so the
  compiled forward takes 939 instead of 1,587 inputs.

The model's own Pallas kernels are in `vllm_torchtpu/kernels/hy_v4_flash`:

- `mla.py`: attention over the paged FP8 cache with sinks, window and DSA
  masks: one call for decode-only requests, one for the rest. FP8 keys are
  converted to bf16 with integer ops in VMEM.
- `indexpool.py`: IndexPool's pooled-key cache update and group selection.
- `indexer_projections.py`: IndexPool's query, head weight and token key
  projections and the key norm (when their weights load as bf16).
- `hc.py`: the iHC mix: the previous block's output added to the streams,
  the pre/post gates, the weighted reduction and the block's RMSNorm in one
  pass. With pre gates only it is also the head that merges the streams
  before the final norm.
- `engram.py`: Engram's device side: the per-head norm and projection of the
  gathered table rows, and, after their all-reduce, the gated update of the
  streams (with the previous block's output added first).
It also uses four shared Pallas kernels: `kernels/mla/prologue.py` runs an
attention layer's projections, norms, RoPE and key absorption up to the MLA
kernel's inputs, `kernels/mla/gated_output.py` runs its W_UV up-projection,
sigmoid gate and o_proj up to the all-reduce (both when the dense weights load
as bf16), `kernels/mla/tensorcore_kv_write.py` writes each step's latent
keys into the FP8 KV cache, and `kernels/collectives/all_reduce.py` holds the
all-reduces (reduce-scatter and all-gather by remote DMA) that
`all_reduce.py` runs: the two-shot up to 768 KiB, the one-shot for the
MoE's decode-sized latent output, and above 768 KiB a bidirectional ring
along the chips' links.

The MoE layers use shared Pallas kernels: `kernels/dense_matmul.py` for the
router's f32 logits and the bf16 latent down and up projections,
`kernels/sigmoid_topk_router.py` for the routing (sigmoid, correction bias,
top-16 and renormalized weights), and `kernels/moe_dense_expert_w8.py` for
the FP8 routed experts: each local expert a token routes to sees every token
(up to 64) or its own tokens gathered by one-hot matmuls, with no sort or
permutation. Steps of more than 2,048 tokens, which the serving command
below does not make, would run `gmm_v2` and
`kernels/megablox/moe_onehot_permute.py` instead. The shared expert, like layer 0's
dense MLP, runs `kernels/swiglu_mlp.py` when its weights load as bf16. With the
serving command below nothing runs on the SparseCores. The lm_head's logits
run `streamed_dense_matmul` (`kernels/dense_matmul.py`), which streams each
chip's vocabulary shard of the weight through VMEM, and the token embedding
runs `kernels/vocab_embedding.py`, which copies each token's row of the
chip's shard by DMA ahead of the all-reduce.

## Serving

On a TPU v6e-8:

```bash
TPU_SPARSE_MLA_NOPE_LAYOUT=tensorcore TPU_SPARSE_MLA_ROPE_LAYOUT=tensorcore \
USE_MOE_SPARSE_CORE=0 TPU_MOE_SKIP_PADDED_TOKENS=1 ONEHOT_MOE_PERMUTE_THRESHOLD=1024 \
vllm serve tencent/Hy4-flash-FP8 \
  --tensor-parallel-size 8 --enable-expert-parallel --enable-ep-weight-filter \
  --kv-cache-dtype fp8 --no-enable-prefix-caching \
  --max-model-len 10240 --max-num-batched-tokens 1024 --max-num-seqs 64
```

The two layout variables are required: the Hy4-Flash kernels read and write
the sparse-MLA caches in the TensorCore layout only. The others are faster:
`TPU_MOE_SKIP_PADDED_TOKENS=1` drops the routes of a step's padding rows from
the routed experts, `USE_MOE_SPARSE_CORE=0` moves the routed rows of EP steps
with the TensorCore kernels instead of SparseCore gathers, and
`ONEHOT_MOE_PERMUTE_THRESHOLD=1024` (`--max-num-seqs` x top-16) keeps every
decode step on the one-hot route move. Without the threshold the auto value
(255 routes on v6e) moves decode steps of 16 tokens or more with gathers, and
the median TPOT rises from 8.9 to 9.2 ms at 1k / 1k, concurrency 1, and from
11.9 to 12.3 ms at concurrency 8.

`examples/hy4_flash_chat.py` is an interactive chat client for the server
(`/think` toggles `reasoning_effort` between `no_think` and `high`).

On v6e, which has no FP8 MXU path, the dense FP8 linears (`q_b_proj`,
`linear_gate`, `o_proj`) load dequantized to bf16; XLA runs FP8-weight
matmuls there at under 100 GB/s (5.7 of 15.7 ms per decode step in an early
build). The routed experts stay FP8 (`gmm_v2`).

### Performance (v6e-8, TP8 + EP, `vllm bench serve`, random data)

The setup was the one above (async scheduling and the default KV cache
sizing), with `--ignore-eos`. TTFT, TPOT and E2E are medians. At concurrency
1 the TPOT varies by up to 0.6 ms between runs.

| Input / output | Concurrency | Requests | Output tok/s | Total tok/s | TTFT (ms) | TPOT (ms) | E2E (s) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1k / 1k | 1 | 6 | 110 | 221 | 71 | 9.0 | 9.3 |
| 1k / 1k | 8 | 32 | 657 | 1313 | 229 | 12.0 | 12.5 |
| 1k / 1k | 32 | 128 | 1653 | 3306 | 239 | 19.0 | 19.7 |
| 1k / 1k | 64 | 256 | 2428 | 4856 | 251 | 25.8 | 26.8 |
| 8k / 1k | 1 | 4 | 104 | 937 | 519 | 9.1 | 9.8 |
| 8k / 1k | 8 | 32 | 492 | 4431 | 816 | 15.4 | 16.5 |
| 8k / 1k | 16 | 64 | 710 | 6392 | 773 | 21.5 | 22.7 |
| 8k / 1k | 32 | 96 | 933 | 8399 | 939 | 32.2 | 34.2 |

The first port ran IndexPool and the iHC mix as XLA ops, attended with the
shared sparse MLA kernel (its keys gathered on the SparseCores) and moved the
MoE routes on the SparseCores. Measured the same way (with the Engram fix for
async scheduling), it reached these output tok/s:

| Input / output | Concurrency | First port | Now | Speedup |
| :--- | ---: | ---: | ---: | ---: |
| 1k / 1k | 1 | 72 | 110 | 1.53x |
| 1k / 1k | 8 | 442 | 657 | 1.49x |
| 1k / 1k | 32 | 1019 | 1653 | 1.62x |
| 1k / 1k | 64 | 1387 | 2428 | 1.75x |
| 8k / 1k | 1 | 58 | 104 | 1.79x |
| 8k / 1k | 8 | 240 | 492 | 2.05x |
| 8k / 1k | 16 | 321 | 710 | 2.21x |
| 8k / 1k | 32 | 368 | 933 | 2.54x |

Its median TTFT was 228 ms at 1k / 1k and 1,837 ms at 8k / 1k (concurrency 1).

### Accuracy (v6e-8, `reasoning_effort=no_think`)

| Benchmark | Protocol | Score | Model card (Base) |
| :--- | :--- | ---: | ---: |
| MMLU-Pro | 12,032 questions, 5-shot CoT, macro / micro | 82.7 / 83.1 | 71.1 (5-shot) |
| ARC-Challenge | 1,172 questions, 0-shot | 96.9 | 95.0 (0-shot) |
| U-MATH | 900 text problems, 0-shot CoT, judged by the served model | 80.9 | 69.8 (5-shot) |

The model card reports these benchmarks for the Base model only, so the
instruct checkpoint scoring above them is expected; a broken port scores far
below. The U-MATH judge saw every `\boxed{}` answer and the problem; an
earlier judge pass that saw only the last box gave 75.9. The first port, before
the Pallas kernels, scored 82.4 / 82.9, 96.8 and 80.3.

## Limitations

- Prefix caching is off. Engram hashes each token's n-grams on the host, so
  under async scheduling every step first waits for the previous step's
  sampled tokens: the host round trip (token copy, hashing, row copy and the
  forward's launch) leaves the chips idle for about 3.3 ms per decode step.
- No pipeline, data or context parallelism, and no speculative decoding (the
  checkpoint's DFly draft is not loaded).
- No reasoning parser: in `reasoning_effort=high` mode the reasoning and its
  closing `</think:opensource>` tag arrive in `content`.
- The IndexPool caches live outside the MLA KV cache spec; the
  `kv_cache_budget` runner hook sets aside their share (about 12.5 % of the
  KV budget at TP8). They are not covered by KV offloading or disaggregated
  serving.
