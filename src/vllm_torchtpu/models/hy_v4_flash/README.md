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
- `all_reduce.py`: the model's TP all-reduce: decode-sized bf16 tensors run
  the Pallas kernel, larger ones vLLM's.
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
- `hc.py`: the iHC mix: the previous block's output added to the streams,
  the pre/post gates, the weighted reduction and the block's RMSNorm in one
  pass.
It also uses three shared Pallas kernels: `kernels/mla/prologue.py` runs an
attention layer's projections, norms, RoPE and key absorption up to the MLA
kernel's inputs (when the dense weights load as bf16),
`kernels/mla/tensorcore_kv_write.py` writes each step's latent keys into the
FP8 KV cache, and `kernels/collectives/all_reduce.py` is the two-shot
all-reduce (reduce-scatter and all-gather by remote DMA) that `all_reduce.py`
runs for small tensors.

The MoE layers use shared Pallas kernels: `gmm_v2` for the FP8 routed
experts, `kernels/router_topk.py` for the top-16 selection (it also reads the
selected experts' weights), and `kernels/megablox/moe_onehot_permute.py` to
move the routed rows of prefill-sized steps. With the serving command below
nothing runs on the SparseCores.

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
| 1k / 1k | 1 | 6 | 112 | 223 | 68 | 8.9 | 9.2 |
| 1k / 1k | 8 | 32 | 659 | 1317 | 239 | 11.9 | 12.4 |
| 1k / 1k | 32 | 128 | 1609 | 3218 | 250 | 19.6 | 20.3 |
| 1k / 1k | 64 | 256 | 2374 | 4749 | 261 | 26.4 | 27.3 |
| 8k / 1k | 1 | 4 | 103 | 926 | 536 | 9.2 | 10.0 |
| 8k / 1k | 8 | 32 | 496 | 4462 | 849 | 15.3 | 16.3 |
| 8k / 1k | 16 | 64 | 711 | 6398 | 807 | 21.4 | 22.7 |
| 8k / 1k | 32 | 96 | 906 | 8150 | 974 | 33.2 | 35.2 |

The first port ran IndexPool and the iHC mix as XLA ops, attended with the
shared sparse MLA kernel (its keys gathered on the SparseCores) and moved the
MoE routes on the SparseCores. Measured the same way (with the Engram fix for
async scheduling), it reached these output tok/s:

| Input / output | Concurrency | First port | Now | Speedup |
| :--- | ---: | ---: | ---: | ---: |
| 1k / 1k | 1 | 72 | 112 | 1.56x |
| 1k / 1k | 8 | 442 | 659 | 1.49x |
| 1k / 1k | 32 | 1019 | 1609 | 1.58x |
| 1k / 1k | 64 | 1387 | 2374 | 1.71x |
| 8k / 1k | 1 | 58 | 103 | 1.78x |
| 8k / 1k | 8 | 240 | 496 | 2.07x |
| 8k / 1k | 16 | 321 | 711 | 2.21x |
| 8k / 1k | 32 | 368 | 906 | 2.46x |

Its median TTFT was 228 ms at 1k / 1k and 1,837 ms at 8k / 1k (concurrency 1).

### Accuracy (v6e-8, `reasoning_effort=no_think`)

| Benchmark | Protocol | Score | Model card (Base) |
| :--- | :--- | ---: | ---: |
| MMLU-Pro | 12,032 questions, 5-shot CoT, macro / micro | 82.8 / 83.3 | 71.1 (5-shot) |
| ARC-Challenge | 1,172 questions, 0-shot | 97.1 | 95.0 (0-shot) |
| U-MATH | 900 text problems, 0-shot CoT, judged by the served model | 80.2 | 69.8 (5-shot) |

The model card reports these benchmarks for the Base model only, so the
instruct checkpoint scoring above them is expected; a broken port scores far
below. The U-MATH judge saw every `\boxed{}` answer and the problem; an
earlier judge pass that saw only the last box gave 76.1. The first port, before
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
