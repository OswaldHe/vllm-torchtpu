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
  command or the Engram reads without its scheduler flag.
- `attention.py`: gated MLA with learnable sinks on every layer.
  Sliding-window layers attend to their last 512 positions, DSA layers to the
  positions IndexPool selects (top-511 groups of 4 plus the unfinished tail).
  Each head's sink logit joins the softmax denominator.
- `engram.py`: hashed n-gram embeddings. The four ~32 GB tables stay in host
  memory, split across TP ranks by hash head, each rank's share on its chip's
  NUMA node; `hooks.py` stages where each token's n-gram ids come from, a
  kernel hashes them on the device (`kernels/hy_v4_flash/engram_hash.py`)
  and another reads the rows (`kernels/hy_v4_flash/engram_gather.py`).
- `model.py`: iHC residual streams (4), dense layer 0, latent MoE layers
  (512 experts, top-16, clamped SwiGLU, shared expert), weight loading. Each
  layer hands its MLP output and post gates to the next layer's iHC mix.
- `all_reduce.py`: the model's TP all-reduce: every bf16 all-reduce runs a
  Pallas kernel picked by size (two-shot, one-shot or ring).
- `hooks.py`: runner hooks (`ModelHooks`): Engram host inputs, IndexPool
  cache allocation, and the parameter banks.
- `param_bank.py`: after loading, stacks each small per-layer tensor (norm
  weights, gates, sinks, routing biases) into one buffer per name, so the
  compiled forward takes 939 instead of 1,587 inputs. The kernels take the
  stacks whole with each layer's index and read its entry themselves
  (`kernels/layer_stacks.py`), so XLA copies no layer's weights out of them.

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
- `engram_hash.py`: the Engram hash of every layer's heads in one call: each
  token's terms row copied by DMA from one packed table, XORed with the
  rows before it (rolled lanes) and taken modulo each head's prime exactly
  in int32. `engram_carry` puts the ids before each chunk on the device
  after a verify window under async scheduling.
- `engram_gather.py`: the Engram table rows, copied from pinned host memory
  as 4 KiB tiles by DMA. In steps of 256 tokens or more the SparseCores'
  scalar subcores issue the copies while the TensorCore computes the two
  layers before each Engram layer; smaller steps copy with the TensorCore.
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
serving command below only the Engram reads of prefill chunks run on the
SparseCores. The lm_head's logits
run `streamed_dense_matmul` (`kernels/dense_matmul.py`), which streams each
chip's vocabulary shard of the weight through VMEM, and the token embedding
runs `kernels/vocab_embedding.py`, which copies each token's row of the
chip's shard by DMA ahead of the all-reduce.

## Serving

On a TPU v6e-8:

```bash
TPU_SPARSE_MLA_NOPE_LAYOUT=tensorcore TPU_SPARSE_MLA_ROPE_LAYOUT=tensorcore \
LIBTPU_INIT_ARGS=--xla_tpu_rerun_latency_hiding_scheduler_post_sc_assignment=true \
USE_MOE_SPARSE_CORE=0 TPU_MOE_SKIP_PADDED_TOKENS=1 ONEHOT_MOE_PERMUTE_THRESHOLD=1024 \
vllm serve tencent/Hy4-flash-FP8 \
  --tensor-parallel-size 8 --enable-expert-parallel --enable-ep-weight-filter \
  --kv-cache-dtype fp8 --no-enable-prefix-caching \
  --max-model-len 10240 --max-num-batched-tokens 1024 --max-num-seqs 64
```

The two layout variables are required: the Hy4-Flash kernels read and write
the sparse-MLA caches in the TensorCore layout only.
The `LIBTPU_INIT_ARGS` flag lets XLA schedule TensorCore work between the
start and the end of a SparseCore call. Without it, XLA waits for each call
right after starting it, so the Engram reads stay on the TensorCore.
`TPU_MOE_SKIP_PADDED_TOKENS=1` hands the routed-expert kernel each step's
padding mask, so the padding rows of a decode step pull in no expert's
weights. `USE_MOE_SPARSE_CORE=0` and `ONEHOT_MOE_PERMUTE_THRESHOLD=1024`
(`--max-num-seqs` x top-16) apply only to steps of more than 2,048 tokens,
which run `gmm_v2` and which this command does not make: they move such a
step's routed rows with the TensorCore kernels instead of SparseCore gathers.

`examples/hy4_flash_chat.py` is an interactive chat client for the server
(`/think` toggles `reasoning_effort` between `no_think` and `high`).

On v6e, which has no FP8 MXU path, the dense FP8 linears (`q_b_proj`,
`linear_gate`, `o_proj`) load dequantized to bf16; XLA runs FP8-weight
matmuls there at under 100 GB/s (5.7 of 15.7 ms per decode step in an early
build). The routed experts stay FP8: `kernels/moe_dense_expert_w8.py` feeds
their FP8 weights to bf16 matmuls.

### Performance (v6e-8, TP8 + EP, `vllm bench serve`, random data)

Both builds below were measured on 2026-12-19, one server start each, with
the serving command above (async scheduling and the default KV cache sizing)
and this benchmark, at each row's input length, concurrency and request
count:

```bash
vllm bench serve --backend vllm --model tencent/Hy4-flash-FP8 \
  --endpoint /v1/completions --dataset-name random \
  --random-input-len 1024 --random-output-len 1024 --ignore-eos \
  --num-prompts 6 --max-concurrency 1 --seed 0 \
  --percentile-metrics ttft,tpot,itl,e2el --metric-percentiles 50,90,99
```

TTFT, TPOT and E2E are medians unless marked p99. At concurrency 1 the TPOT
varies by up to 0.6 ms between server starts (a second 1k / 1k run of the
Pallas build gave 126 output tok/s). The p99 TTFT grows with concurrency
because the benchmark sends a full batch at once and the server prefills at
most 1,024 tokens per step, so the batch's last request waits for the
others' prefills.

**Pallas build** (commit `a88219a5`): the forward runs as the Pallas kernels
listed above, and nothing runs on the SparseCores.

| Input / output | Concurrency | Requests | Output tok/s | Total tok/s | TTFT (ms) | TTFT p99 (ms) | TPOT (ms) | TPOT p99 (ms) | E2E (s) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1k / 1k | 1 | 6 | 124 | 249 | 60 | 75 | 7.9 | 8.3 | 8.2 |
| 1k / 1k | 8 | 32 | 736 | 1473 | 197 | 431 | 10.7 | 10.8 | 11.1 |
| 1k / 1k | 32 | 128 | 1870 | 3739 | 206 | 1,632 | 16.9 | 17.0 | 17.4 |
| 1k / 1k | 64 | 256 | 2763 | 5525 | 217 | 3,297 | 22.7 | 22.8 | 23.5 |
| 8k / 1k | 1 | 4 | 117 | 1054 | 451 | 457 | 8.1 | 8.2 | 8.7 |
| 8k / 1k | 8 | 32 | 546 | 4912 | 708 | 3,345 | 13.9 | 14.1 | 14.9 |
| 8k / 1k | 16 | 64 | 799 | 7195 | 677 | 6,729 | 19.0 | 19.4 | 20.2 |
| 8k / 1k | 32 | 96 | 1057 | 9515 | 821 | 14,002 | 28.6 | 28.8 | 30.3 |

**First port** (commit `7fd6ddda` with the Engram fix for async scheduling,
`25374ea7`, applied): it ran IndexPool and the iHC mix as XLA ops, attended
with the shared sparse MLA kernel (its keys gathered on the SparseCores) and
moved the MoE routes on the SparseCores. It was served without the three MoE
variables of the serving command.

| Input / output | Concurrency | Requests | Output tok/s | Total tok/s | TTFT (ms) | TTFT p99 (ms) | TPOT (ms) | TPOT p99 (ms) | E2E (s) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1k / 1k | 1 | 6 | 72 | 144 | 228 | 260 | 13.7 | 13.9 | 14.3 |
| 1k / 1k | 8 | 32 | 442 | 884 | 855 | 1,786 | 17.3 | 18.0 | 18.4 |
| 1k / 1k | 32 | 128 | 1019 | 2039 | 862 | 6,878 | 30.2 | 31.0 | 31.8 |
| 1k / 1k | 64 | 256 | 1387 | 2774 | 864 | 13,897 | 44.9 | 45.5 | 46.8 |
| 8k / 1k | 1 | 4 | 58 | 522 | 1,837 | 2,292 | 15.4 | 15.4 | 17.5 |
| 8k / 1k | 8 | 32 | 240 | 2157 | 2,719 | 14,709 | 30.4 | 31.2 | 33.8 |
| 8k / 1k | 16 | 64 | 321 | 2890 | 2,732 | 28,104 | 46.4 | 47.9 | 50.8 |
| 8k / 1k | 32 | 96 | 368 | 3311 | 4,542 | 58,415 | 76.2 | 77.2 | 83.5 |

The Pallas build over the first port:

| Input / output | Concurrency | Output tok/s | TTFT | TPOT |
| :--- | ---: | ---: | ---: | ---: |
| 1k / 1k | 1 | 1.73x | 3.8x lower | 1.73x lower |
| 1k / 1k | 8 | 1.67x | 4.3x lower | 1.62x lower |
| 1k / 1k | 32 | 1.83x | 4.2x lower | 1.79x lower |
| 1k / 1k | 64 | 1.99x | 4.0x lower | 1.98x lower |
| 8k / 1k | 1 | 2.02x | 4.1x lower | 1.89x lower |
| 8k / 1k | 8 | 2.28x | 3.8x lower | 2.18x lower |
| 8k / 1k | 16 | 2.49x | 4.0x lower | 2.44x lower |
| 8k / 1k | 32 | 2.87x | 5.5x lower | 2.67x lower |

To serve the first port again, check it out in a worktree and serve from
its sources:

```bash
git worktree add --detach ../hy4-first-port 7fd6ddda
git -C ../hy4-first-port cherry-pick --no-commit 25374ea7
PYTHONPATH=../hy4-first-port/src TPU_SPARSE_MLA_NOPE_LAYOUT=tensorcore \
TPU_SPARSE_MLA_ROPE_LAYOUT=tensorcore vllm serve tencent/Hy4-flash-FP8 ...
```

### Accuracy (v6e-8, `reasoning_effort=no_think`)

| Benchmark | Protocol | Pallas build | First port | Model card (Base) |
| :--- | :--- | ---: | ---: | ---: |
| MMLU-Pro | 12,032 questions, 5-shot CoT, macro / micro | 82.9 / 83.4 | 82.4 / 82.9 | 71.1 (5-shot) |
| ARC-Challenge | 1,172 questions, 0-shot | 96.9 | 96.8 | 95.0 (0-shot) |
| U-MATH | 900 text problems, 0-shot CoT, judged by the served model | 81.7 | 80.3 | 69.8 (5-shot) |

The Pallas build is commit `a88219a5`, measured on 2026-12-19 on the server
of the speed table; the first port is the build described there. The model
card reports these benchmarks for the Base model only, so the instruct
checkpoint scoring above them is expected; a broken port scores far below.
The U-MATH judge saw every `\boxed{}` answer and the problem; a judge pass
that saw only the last box gave 75.7 for the Pallas build.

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
