# Tencent Hy4-Flash (`hy_v4_flash`)

Self-contained TPU model directory for the text backbone of
[`tencent/Hy4-flash-FP8`](https://huggingface.co/tencent/Hy4-flash-FP8)
(`HYV4FlashForConditionalGeneration`, `model_type` `hy_v4_flash`), ported
from upstream vLLM's CUDA-only `vllm/models/hy_v4_flash`.

- **Support tier**: `Experimental`
- **Modalities**: text only. The vision tower (`vit.*`) in the checkpoint is
  skipped.
- **Speculative decoding**: the checkpoint's DFly draft layers
  (`model.dfly_layers.*`), served with the model card's
  `--speculative-config '{"num_speculative_tokens": 5, "method": "dfly"}'`
  ([Speculative decoding](#speculative-decoding-dfly)).

[`docs/reports/hy4_flash_tpu_v6e.md`](../../../../docs/reports/hy4_flash_tpu_v6e.md)
is a report on the whole port: the Pareto fronts, the speed after each
step, the SparseCore work, the changes to the speculation algorithm, a
device trace and the cost of serving.

## Directory Layout

- `config.py`: `HYV4FlashConfig`, the checkpoint's top-level config (vLLM
  0.34 has no `hy_v4_flash` config), registered with transformers by a
  `plugin_load` patch.
- `entry.py`: `TPUHYV4FlashConfig`, the import-clean config hook, which
  rejects unsupported parallelism, pins each worker's threads to its chip's
  NUMA node (`tpu_cpu_pinning`), requires the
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
- `sequence_parallel.py`: with `TPU_HY4_SEQUENCE_PARALLEL`, the iHC streams
  split across the TP ranks in steps of 512 tokens or more: block outputs
  are reduce-scattered and each mix's output is all-gathered (the ring's two
  phases as separate kernels).
- `hooks.py`: runner hooks (`ModelHooks`): Engram host inputs (and, under
  async scheduling with drafts, the ids before each chunk that only the
  device knows), IndexPool cache allocation, and the parameter banks.
- `dfly_config.py`, `dfly.py`, `dfly_proposer.py`: the DFly drafter: its
  settings from the target's `config.json` (a `DFlashSpeculatorConfig`), its
  five decoder layers, and the proposer that runs them on the target's
  caches ([Speculative decoding](#speculative-decoding-dfly)).
- `tree.py`: the one-request step that verifies a second draft path as a
  second request on a scratch copy of the request's newest KV page
  ([Second path at concurrency 1](#second-path-at-concurrency-1)).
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
along the chips' links. Split streams use the ring's reduce-scatter and
all-gather alone, over blocks of whole rows.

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
  --kv-cache-dtype fp8 \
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

`TPU_HY4_SEQUENCE_PARALLEL=1` splits the four iHC residual streams across
the TP ranks in steps of 512 tokens or more (`sequence_parallel.py`). Each
rank mixes the streams of its own eighth of the tokens. The attention and
MLP outputs are reduce-scattered instead of all-reduced, and each mix's
output is all-gathered. Without the split, every rank mixed the streams of
every token: 34.5 µs per mix at 1,024 tokens, 2.8 ms of a 40 ms step. With
DFly on sonnet 1k / 1k at concurrency 64, 96 and 128, output tok/s rose
from 7,297, 7,939 and 8,001 to 7,547, 8,278 and 8,454 (commit `95f6eae3`,
one server start each). The sums round in another order, so greedy outputs
differ in the last bits. Paired per question, ARC-Challenge stayed at
96.93, and the first 2,000 MMLU-Pro questions changed by +0.95 points (95 %
CI ±1.23). Each MoE layer also routes its own eighth of the rows, and the
ring all-gather carries the routing (ids and weight bits) in the same
steps. At concurrency 96 the routing kernel then takes 0.22 ms of a
forward instead of 0.75 ms. Output tok/s at concurrency 128 rose to 8,766
and 8,675 in two server starts (commit `c9146ac9`), and the greedy outputs
stayed the same. The setting is off by default, and the configuration of
[Speeds of the recommended configuration](#speeds-of-the-recommended-configuration)
turns it on.

In split steps of 1,024 tokens or more, each MoE layer also projects its
own rows to the routed experts' 1,536-lane latent before the all-gather,
and it reduce-scatters the experts' latent sums instead of 3,072-lane
outputs. The up projection and the shared expert then run on the rank's
rows (`FlashMoE.latent_rows`). For that, every rank keeps the shared
experts' full weights (1.1 GiB), so the KV cache holds 260,096 tokens
instead of 302,080. At concurrency 96, mixed 1,024-token forwards took
30.5 to 30.9 ms instead of 31.4 to 31.9 ms, and decode-only ones took
about 0.8 ms longer. A 32k prefill chunk took 1.4 ms less, and time to
first token for one 32k prompt fell from 1,191 to 1,146 ms. On sonnet
1k / 1k at concurrency 64, 96 and 128, output tok/s went from 8,264,
9,182 and 9,535 to 8,319, 9,366 and 9,509. ARC-Challenge and MMLU-Pro
stayed within their paired 95 % intervals. At 8k context and concurrency
32, the KV cache reached 99 % instead of 73 %. `TPU_HY4_SP_LATENT_MOE=0`
keeps the memory for the KV cache.

In split steps the IndexPool's `[T, 1, W]` words pass a conditional that
all-gathers each rank's rows when the ranks split a long prefill. Its
gathering branch works on `[T, W]` rows and hands the words back through
a Pallas copy (`gather_own_rows_shard`), so the conditional keeps the
layout the MLA kernels read. With an XLA view or reshape there, the words
took the rows' layout, and every DSA layer copied them back for its two
attention calls and staged them through VMEM: 33 µs a layer at
concurrency 96. The merge of the SparseCores' rows now writes the words
in place (11 µs). Mixed forwards at concurrency 96 took 0.3 to 0.4 ms less
outside attention, and outputs stayed the same (16 sonnet prompts, three
32k prompts).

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

## Speculative decoding (DFly)

The checkpoint carries a DFly drafter: five decoder layers (Hy4-Flash's
MLA with sinks and a dense SwiGLU) that share the target's embedding and LM
head. Serve it with the serving command above plus the model card's
speculative config:

```bash
vllm serve tencent/Hy4-flash-FP8 ... \
  --speculative-config '{"num_speculative_tokens": 5, "method": "dfly"}'
```

`num_speculative_tokens` is `dfly_block_size - 1` = 5 (or left out) up to
13 ([Longer windows and draft skipping](#longer-windows-and-draft-skipping)).
Each step:

- The target verifies each request's last sampled token and its five
  drafts in one forward, and the rejection sampler keeps the drafts before
  the first one it rejects, plus one token of its own.
- The drafter runs one forward over a six-token block per request: that
  sampled token, its embedding fused with the target's final hidden state,
  then five mask tokens. Draft layer `i` keeps no cache of its own: it
  writes its block's latent KV into the cache of target layer
  `dfly_target_kv_layers[i]` (sparse layers 25, 29, 33, 37 and 41) and
  attends to the groups the target's IndexPool selected for the last
  accepted token, plus its own block.
  The draft program is compiled per token bucket, so its all-reduces run
  the Pallas kernels of `all_reduce.py`.
- It then reads the drafts one at a time: draft `k` is the greedy token of
  the target's LM head at slot `k + 1`'s hidden state, corrected with the
  embedding of the token before it. Each rank takes the argmax of its
  vocabulary shard, and only those are gathered.
- Async scheduling stays on. The host stages a step before the last one's
  verification is known, so for a request whose chunk follows a verify
  window the ids just before it are taken on the device
  (`kernels/hy_v4_flash/engram_hash.py`, `engram_carry`).

Drafts are greedy for every request, and the rejection sampler treats
them so (they come without probabilities): sampled outputs still follow
the target's distribution. The checkpoint's confidence head, which scores
drafts for adaptive verification, is not loaded.

### Performance (v6e-8)

Measured on 2026-12-20 at commit `939699f0`, one server start each: the
serving command above (with `TPU_EXPERT_PLACEMENT` set to a calibrated
expert placement), with and without the speculative config. Spec-Bench is
its 480 natural prompts (13 categories), greedy, `no_think`, up to 512
output tokens. The random rows use the benchmark of the speed table above,
which sets no temperature, so the server samples with the checkpoint's
`generation_config.json` (temperature 0.9). TTFT and TPOT are medians.

| Workload | Concurrency | Output tok/s (plain / DFly) | Speedup | TTFT ms (plain / DFly) | TPOT ms (plain / DFly) | Acceptance length |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Spec-Bench | 1 | 224 / 420 | 1.88x | 22 / 25 | 4.41 / 2.24 | 2.89 |
| Spec-Bench | 8 | 1087 / 1628 | 1.50x | 29 / 45 | 7.16 / 4.48 | 2.89 |
| Spec-Bench | 32 | 2400 / 3692 | 1.54x | 44 / 81 | 13.02 / 7.72 | 2.90 |
| Spec-Bench | 64 | 3510 / 5139 | 1.46x | 68 / 106 | 17.38 / 10.67 | 2.91 |
| random 1k / 1k | 1 | 218 / 587 | 2.70x | 46 / 46 | 4.50 / 1.58 | 4.24 |
| random 1k / 1k | 8 | 1135 / 2293 | 2.02x | 137 / 78 | 6.93 / 3.14 | 4.55 |
| random 1k / 1k | 32 | 2580 / 4614 | 1.79x | 138 / 130 | 12.27 / 5.77 | 4.29 |
| random 1k / 1k | 64 | 3675 / 6199 | 1.69x | 147 / 221 | 17.10 / 8.69 | 4.22 |
| random 8k / 1k | 1 | 202 / 180 | 0.89x | 329 / 334 | 4.65 / 5.64 | 1.38 |
| random 8k / 1k | 8 | 811 / 649 | 0.80x | 539 / 433 | 9.29 / 9.05 | 1.79 |
| random 8k / 1k | 16 | 1105 / 834 | 0.75x | 521 / 523 | 13.73 / 15.10 | 1.80 |
| random 8k / 1k | 32 | 1392 / 1035 | 0.74x | 599 / 1099 | 21.59 / 23.06 | 1.87 |

The acceptance length is the mean number of tokens a verify step keeps per
request, the bonus token included (at most 6). DFly is faster where drafts
are accepted: natural text (2.9) and the short random prompts (4.2 to 4.6),
1.5x to 1.9x on Spec-Bench and up to 2.7x at concurrency 1. A verify forward
costs more than a plain decode forward (at concurrency 1, 5.65 ms against
4.84 ms, mostly MoE layers loading more experts for six tokens than for
one), so DFly loses where few drafts are accepted: on the random 8k
prompts, sampled at temperature 0.9, a step keeps 1.4 to 1.9 tokens and
DFly is 11 to 26 % slower than plain decoding.

That loss comes from what is sampled, not from the context length: the
same random 8k / 1k benchmark at concurrency 1 with `--temperature 0`
keeps 5.2 tokens a step and gives 594 output tok/s (1.29 ms TPOT). On
natural text, a greedy chat request over 6.6k tokens of Spec-Bench
questions keeps 4.0 tokens a step when asked to summarize them and 1.9
when asked to answer one of them in detail, as the same question alone
does (1.8). DFly's TTFT is also higher at high concurrency: each running
request takes six of a step's 1,024 batched tokens instead of one, which
leaves less room for prefill chunks.

With DFly on, `TPU_GREEDY_TOP_TOKENS=1` makes greedy verify steps take the
vocabulary-parallel argmax instead of all-gathering the logits. With five
drafts at commit `939699f0`, it changed Spec-Bench throughput by -7 % to
+4 % across these concurrencies. With seven drafts at commit `6900b2ea`, it
raised sonnet 1k / 1k output tok/s at concurrency 96 from 6,936 to 7,563,
and the greedy outputs at concurrency 1 stayed the same (16 of 16). At
concurrency 1 to 32 it changed output tok/s by -1.3 % to +1.6 % (commit
`ed3e2054`). The recommended configuration sets it.

Accuracy with DFly at commit `939699f0` (the harness of the accuracy table
above): ARC-Challenge 96.8, U-MATH 75.2 (80.3 rejudged), MMLU-Pro 83.1
micro / 82.7 macro, against 96.8, 76.2 (80.7) and 83.1 micro without
speculation at commit `fb3a7a39`. Across those evals the drafts averaged
3.7 tokens a step.

### Changes to the speculation algorithm

The checkpoint's DFly drafts five tokens for every request in every step,
and acceptance falls with the draft's position: on the code prompts of the
table below, 0.85, 0.69, 0.56, 0.46 and 0.37 at positions 1 to 5; on XSum
summaries, 0.67, 0.42, 0.28, 0.18 and 0.11. Each change below is an
environment setting, off by default. The recommended configuration uses
changes 1 to 4 and 7, and change 8 for a single stream.

1. **Longer windows** (`num_speculative_tokens` up to 13; `5005a268`,
   `301ba9f7`). The drafter appends `K - 5` mask slots to its block and
   reads drafts from them. The IndexPool key ring of each page grew from 8
   to 16 rows, because a window of `K` drafts restarts up to `K` tokens
   back.
2. **Online acceptance estimate** (`TPU_HY4_DFLY_SKIP_DRAFTS=1`;
   `22778839`). The drafter learns during serving, without training, how
   often each of its drafts is right. A table shared by all requests keeps
   the counts (accepted, trials) for each draft position and each of 16
   buckets of the draft's probability `p` (bucket `floor(16 p)`). After
   each verify, the drafter's program adds every request's outcomes: each
   draft up to the first rejected one is a trial, and each draft before it
   is accepted. A cell that gains trials first decays toward its prior,
   `counts = 0.995 * counts + 0.005 * prior`; an unseen cell starts at its
   bucket's midpoint with the weight of 4 trials. A draft's rate `r` is its
   cell's accepted / trials, and its survival `s_k = r_1 * ... * r_k`
   estimates the chance that the first `k` drafts are all accepted
   (`dfly_memory.calibrate`).
3. **Draft skipping** (`0a6421d3`, `ce68dda3`). A draft whose survival is
   below a threshold becomes a skipped token. Each request then verifies
   its own number of drafts in a window of fixed length, so no program
   recompiles when the draft length changes. The MoE routes a skipped token
   to no expert, and the FP8 MoE kernel streams only the experts that live
   tokens route to, so a skipped draft saves most of its verify cost: about
   50 µs at one request and at eight. The rejection sampler counts a
   skipped token as rejected.
4. **Adaptive threshold** (`TPU_HY4_DFLY_SKIP_BELOW=0`; `ae23fd9d`). A draft
   stays when its survival is more than the tokens its verify time would
   give at the step's own rate:
   `s_k >= 50 µs * T / (5,800 µs + 800 µs * B)`, where `B` is the step's
   number of requests and `T` its expected tokens, the sum over its
   requests of `1 + s_1 + ... + s_K`. The three constants come from
   profiles of the v6e-8 server (`STEP_US`, `STEP_REQUEST_US` and
   `VERIFY_TOKEN_US` in `dfly_memory.py`). The threshold is about 0.015 for
   one request writing prose and about 0.25 for eight requests writing
   code. In a step of more than 64 verify rows
   (`moe_dense_expert_w8.GATHER_ROWS`), the FP8 MoE kernel gathers each
   expert's tokens into tiles of 128 rows instead of running every token
   through every expert, so a draft adds almost no MoE work. Such a step
   keeps every draft (`32d15cb5`): on sonnet 1k / 1k, output tok/s rose by
   2.7 to 4 % at concurrency 16 to 96, and Spec-Bench at concurrency 32
   stayed at 3,813 tok/s.
5. **Token memory on the SparseCores** (`TPU_HY4_DFLY_MEMORY=1`;
   `91d32d04`, `aaf5c430`, `c69f10a4`, `03ffce28`, `50ce106b`, `1b9c6e7a`,
   `173af15b`, `2c719e40`). Each request keeps its prompt and output in a
   device history. A SparseCore kernel
   (`kernels/hy_v4_flash/token_memory_sc.py`) finds the latest earlier
   occurrence of the longest suffix (2 to 8 tokens) of the request's text
   and returns the tokens that followed it. The same call searches the text
   extended by the drafter's first 3, 5 and 7 drafts, so the memory can also
   continue the drafter's drafts. The memory's rate per match length is
   learned as in change 2: shared counts with a prior of 0.5 over 4 trials,
   and each request's own counts, which outweigh the shared ones after 8
   trials. Where both propose the same token, the two rates combine as
   independent experts, `r_d r_m / (r_d r_m + (1 - r_d)(1 - r_m))`. Each
   request takes the proposal with the longest expected accepted length.
   The search takes 4 to 8 µs on one SparseCore vector subcore while the
   TensorCore runs the drafter's layers, and the TensorCore waits 0.1 µs
   for its result.
6. **A window length per token bucket** (`e2a6a446`, `f5221fe4`). With
   vLLM's `num_speculative_tokens_per_batch_size`, each token bucket
   compiles one verify window length, so thirteen drafts with the memory
   run only while one request runs.
7. **Retrained hidden correction** (`TPU_HY4_DFLY_WEIGHTS`; `b6d85a69`,
   `e3f6f516`). The drafter was trained for five drafts. Only its
   47M-parameter hidden correction is retrained, on the drafter's own slot
   states at seven drafts
   ([Retrained hidden correction](#retrained-hidden-correction)).
8. **Second path** (`TPU_HY4_DFLY_TREE=1`; `02dea284`, `9b28ad02`,
   `cf2cd4f6`, `8bdafa4c`, `86b3d884`, `475fcab5`, `2c9d643a`, `17b6189a`,
   `8738d399`). A one-request step of greedy requests verifies a second
   draft path next to the chain. The path branches at the depth `j` with
   the highest `p_1 * ... * p_(j-1) * q_j`, where `p_i` is the drafter's
   probability of its draft at depth `i` and `q_j` that of its runner-up at
   depth `j`: the chance that the chain is right up to `j` and the
   runner-up takes over there. The path is that runner-up and the drafter's
   greedy continuation of it, drafted as one extra row in the drafter's
   passes; its drafts with survival below 0.05 are skipped. One request's
   8-token window fills half of the smallest token bucket (16), so the
   target verifies the path as a second request in rows 8 to 15 of the
   same program. The path's newest KV page maps to the null block, which a
   Pallas kernel (`kernels/page_copy.py`) fills with a copy of the
   request's page inside the forward. When the path accepts more tokens,
   its rows replace the chain's and the next forward copies the page back.
   Both paths are scored against the target's greedy tokens, so the output
   doesn't change. `TPU_HY4_DFLY_TREE_MAX_CONTEXT` and
   `TPU_HY4_DFLY_TREE_COST*` turn the path off where it costs more than it
   gains (`17101168`, `7c4bca4f`).

| Goal | Changes | Measured on the prompts of the table below |
| :--- | :--- | :--- |
| Acceptance that improves as the speculator learns the token distribution | 2 and 5 learn online; 7 trains offline | Tokens a step at concurrency 1 rose 15 to 31 % over the start, by the same factor in each quarter of a run (code, paired per request: 1.30, 1.34, 1.33 and 1.30). The retrained correction alone adds 3.0 to 6.5 % on held-out prompts. The online estimate learns which drafts to verify, not better drafts, and the test-time-training memories in the next table didn't raise acceptance. |
| Draft length that follows the drafter's alignment, with SparseCores for the dynamic parts | 3, 4, 5 and 6 | Skipping changes no output. At concurrency 8 without the second path, TPOT fell 1.5 to 12.4 % against the start. The memory's SparseCore search hides behind the drafter's layers and cuts HumanEval TPOT by 25 % at concurrency 1 against five drafts (seven drafts alone: 13 %), but costs 1 to 2 % on prompts that don't repeat, so the recommended configuration leaves it off. In every configuration the SparseCores also select the IndexPool's KV groups and compact the DSA verify windows of programs with 32 tokens or more. |
| Tree search for a flatter per-position acceptance | 8 | Against the same configuration without it, at concurrency 1: tokens a step +9.2 to +12.4 % and TPOT -4.8 to -5.8 %. Acceptance on code rose at every position, from 0.86, 0.72, 0.60, 0.50, 0.41, 0.33 and 0.27 to 0.91, 0.79, 0.67, 0.57, 0.48, 0.39 and 0.33. At concurrency 8, TPOT rose 1.2 to 2.4 %. |

These methods were measured and aren't used:

| Method | Result |
| :--- | :--- |
| A per-request delta-rule memory (8 heads of 64 x 64, written after each verify, read before the LM head), trained by unrolling 13,625 requests | validation cross-entropy 2.2005, against 2.1693 without it |
| A nearest-neighbor memory of the request's corrected slot states | accepted drafts within 0.02 of the drafter's at every step range; with a bank of 2M training states routed by task, +0.22 on code and -0.4 on math at steps 2 to 4 |
| The hidden correction fine-tuned per task | -0.3 to +1.6 % accepted drafts |
| A memory of other requests' texts (an n-gram table over all requests) | 0.97 to 1.04 times the tokens a step of the request's own memory, except on repeated prompts |
| A window length set each step from recent acceptance | an oracle gains at most 2 % over change 4 |
| Thirteen drafts with a correction retrained for them | 3.5 % slower (geomean paired TPOT against change 7 at seven drafts) |
| Changes 5 and 6 with the retrained correction | 1.4 to 1.5 % slower on fresh prompts and Spec-Bench, 1.3 % faster on held-out prompts (HumanEval -13 %) |
| SparseCore DSA compaction in the second path's 16-token programs | wrong outputs at 16k tokens; refused at load (`e3af5ecc`) |

### Before and after on standard tasks

Measured on 2026-12-24 at commit `e3af5ecc`, one server start for each
configuration, greedy, `no_think`, up to 1,024 output tokens. The start is
the checkpoint's DFly (five drafts, no skipping, the checkpoint's
correction). The final configuration is seven drafts, adaptive skipping
and the retrained correction (changes 1 to 4 and 7), with the second path
and `TPU_HY4_DFLY_TREE_MAX_CONTEXT=4096` (change 8):

```bash
TPU_HY4_DFLY_SKIP_DRAFTS=1 TPU_HY4_DFLY_SKIP_BELOW=0 \
TPU_HY4_DFLY_WEIGHTS=correction.safetensors \
TPU_HY4_DFLY_TREE=1 TPU_HY4_DFLY_TREE_MAX_CONTEXT=4096 vllm serve tencent/Hy4-flash-FP8 ... \
  --speculative-config '{"num_speculative_tokens": 7, "method": "dfly"}'
```

Each set has 40 prompts at concurrency 1 and 100 at concurrency 8 (the
Extract set has 83). No tuning or training used the first four:
python_code_instructions_18k_alpaca rows 6600-6699, XSum test rows
2300-2399 (summarize in a few sentences), WMT16 German to English test rows
131-230 and MMLU-Pro test questions (answer with reasons). The JSON and
writing sets scored earlier decisions: NousResearch json-mode-eval, and the
no_robots train prompts 100-182 of the Extract category (asked for JSON)
and 200-299 of the Generation category. Tokens a step
and the acceptance by position come from the server's counters; TPOT
changes are paired per request.

| Prompts | Tokens a step, c1 | Median TPOT c1, ms | TPOT change, c1 | TPOT change, c8, second path off / on |
| :--- | ---: | ---: | ---: | ---: |
| Python code instructions | 3.92 -> 5.14 | 1.77 -> 1.43 | -16.3 % | -12.4 % / -10.8 % |
| XSum summaries | 2.66 -> 3.07 | 2.50 -> 2.38 | -3.7 % | -1.5 % / +0.5 % |
| WMT16 German to English | 2.66 -> 3.11 | 2.46 -> 2.29 | -7.1 % | -4.4 % / -3.6 % |
| MMLU-Pro with reasons | 3.49 -> 4.32 | 1.81 -> 1.56 | -10.5 % | -9.2 % / -7.5 % |
| json-mode-eval | 4.56 -> 5.93 | 1.27 -> 1.06 | -15.2 % | not run / -21.5 % |
| no_robots Extract as JSON | 4.69 -> 5.92 | 1.43 -> 1.28 | -11.5 % | not run / -9.0 % |
| no_robots Generation | 1.94 -> 2.32 | 3.52 -> 3.13 | -10.6 % | not run / -10.1 % |

| Prompts | Acceptance by draft position, c1, start | Final |
| :--- | :--- | :--- |
| Python code instructions | 0.85 0.69 0.56 0.46 0.37 | 0.91 0.79 0.67 0.57 0.48 0.39 0.33 |
| XSum summaries | 0.67 0.42 0.28 0.18 0.11 | 0.76 0.51 0.33 0.21 0.13 0.08 0.05 |
| MMLU-Pro with reasons | 0.79 0.61 0.46 0.35 0.27 | 0.85 0.69 0.54 0.43 0.33 0.27 0.21 |
| json-mode-eval | 0.86 0.79 0.71 0.63 0.57 | 0.89 0.81 0.74 0.68 0.63 0.59 0.58 |
| no_robots Generation | 0.52 0.24 0.11 0.05 0.03 | 0.65 0.34 0.16 0.08 0.04 0.02 0.01 |

The same two servers at concurrency 1 on the sweep of
[Speeds of the recommended configuration](#speeds-of-the-recommended-configuration)
(sonnet rows: 16 requests, 1,024 output tokens with `--ignore-eos`; from
8k on, the context limit turns the second path off):

| Prompts | Output tok/s | TTFT ms | TPOT ms | Tokens a step |
| :--- | ---: | ---: | ---: | ---: |
| sonnet 1k / 1k | 621 -> 661 | 48 -> 48 | 1.38 -> 1.32 | 4.31 -> 5.09 |
| sonnet 8k / 1k | 525 -> 555 | 327 -> 327 | 1.60 -> 1.47 | 4.43 -> 4.91 |
| sonnet 16k / 1k | 417 -> 437 | 687 -> 689 | 1.61 -> 1.48 | 4.22 -> 4.68 |
| sonnet 32k / 1k | 317 -> 334 | 1,534 -> 1,538 | 1.48 -> 1.32 | 4.79 -> 5.57 |
| Spec-Bench, 80 prompts | 425 -> 440 | 26 -> 26 | 2.22 -> 2.14 | 2.88 -> 3.29 |
| math reasoning, thinking on | 493 -> 515 | 25 -> 26 | 1.89 -> 1.77 | 3.39 -> 3.97 |

Greedy outputs at concurrency 1 were the start's on all 280 prompts, and
the final configuration's were the same configuration's without the second
path on all 160 of the first four sets. All three servers passed the smoke
test (13 of 13). ARC-Challenge (the harness of the accuracy table above)
scored 96.9 at the start, 96.8 in the final configuration and 97.0 without
the second path.

### Longer windows and draft skipping

`num_speculative_tokens` above 5 extends the drafter's block past its
trained length with more mask slots. With `TPU_HY4_DFLY_SKIP_DRAFTS=1`, each
draft carries a survival estimate learned online from the verify outcomes
(by position and softmax bucket), and the drafts whose survival is below
`TPU_HY4_DFLY_SKIP_BELOW` become a mask token that the MoE layers skip; 0
adapts the threshold to each step's requests and expected tokens.
`TPU_HY4_DFLY_MEMORY=1` adds a per-request token memory searched on the
SparseCores, whose continuations of the request's own text can fill the
window past the drafter's drafts (`TPU_HY4_DFLY_DRAFTER_DRAFTS`).

Measured on 2026-12-22 at commit `1412a6b0` against the plain 5-draft
configuration, on prompts none of these settings were tuned on: HumanEval
100-163, no_robots Coding, Extract (asked for JSON) and Generation prompts,
and Spec-Bench's first turns; greedy, `no_think`, up to 1,024 tokens; median
TPOT, paired per request.

| Prompts | `num_speculative_tokens: 7` + skip (adaptive), c1 / c8 | `13` + skip + memory, c1 / c8 |
| :--- | ---: | ---: |
| HumanEval (the answer repeats the prompt's function) | -12 % / -11 % | -24 % / -15 % |
| no_robots Coding, Extract as JSON | -2 to -6 % / -4 to -7 % | -6 to -1 % / +4 to +6 % |
| no_robots Generation | 0 to +1 % / -7 % | +3 % / +6 % |
| Spec-Bench, 6 groups | 0 to -4 % / -1 to -6 % | -2 to +2 % / +4 to +12 % |

Seven drafts with adaptive skipping were never slower than the default
beyond run noise, and their greedy outputs at concurrency 1 were the
default's on every prompt. Thirteen-token windows with the memory (and
`TPU_HY4_DFLY_DRAFTER_DRAFTS=7`) win only where the output repeats the
prompt verbatim: elsewhere they accept at most 6 % more tokens a step than
seven drafts, while each step at concurrency 8 costs about 12 % more; at
seven drafts the memory adds no acceptance. For general serving:

```bash
TPU_HY4_DFLY_SKIP_DRAFTS=1 TPU_HY4_DFLY_SKIP_BELOW=0 vllm serve tencent/Hy4-flash-FP8 ... \
  --speculative-config '{"num_speculative_tokens": 7, "method": "dfly"}'
```

For coding that repeats its prompt at low concurrency, vLLM's batch-size
draft schedule verifies thirteen drafts with the memory while one request
runs and seven from two requests on. Each token bucket then verifies one
window length (bucket 16 runs 14-token windows, the larger ones 8-token
windows), so eight requests step as fast as on a seven-draft server, and
only the one-request draft program searches the memory:

```bash
TPU_HY4_DFLY_SKIP_DRAFTS=1 TPU_HY4_DFLY_SKIP_BELOW=0 TPU_HY4_DFLY_MEMORY=1 \
TPU_HY4_DFLY_DRAFTER_DRAFTS=7 vllm serve tencent/Hy4-flash-FP8 ... \
  --speculative-config '{"num_speculative_tokens": 13, "method": "dfly",
    "num_speculative_tokens_per_batch_size": [[1, 1, 13], [2, 64, 7]]}'
```

Measured on 2026-12-22 at commit `e96a19e3` against the plain 5-draft
configuration started from the same commit, on the prompts above (TPOT,
c1 / c8):

| Prompts | `7` + skip (adaptive) | schedule `[[1, 1, 13], [2, 64, 7]]` + memory |
| :--- | ---: | ---: |
| HumanEval | -13 % / -11 % | -25 % / -12 % |
| no_robots Coding, Extract as JSON | -2 to -7 % / -6 to -7 % | -1 to -6 % / -5 % |
| no_robots Generation | -1 % / -8 % | -1 % / -7 % |
| Spec-Bench, 6 groups | -3 to +3 % / -1 to -6 % | -1 to +3 % / -1 to -6 % |

Greedy outputs at concurrency 1 were the default's on every prompt for
both. The schedule accepts 27 % more tokens a step than seven drafts on
HumanEval at concurrency 1, and on JSON extraction its gain grows along the
answer (+4 % in the first 128 tokens, +29 % past 512). Elsewhere it is up
to 2 % slower than seven drafts at concurrency 1, where the memory's drafts
cost verify time without being accepted. At concurrency 8 its steps take
as long as seven drafts' (13.36 against 13.37 ms on Coding), and its TPOT is
within 3 %. The same configuration varies by up to 3 % at concurrency 1
between server starts.

### Retrained hidden correction

The checkpoint's drafter was trained for blocks of six (five drafts), so a
seven-draft window reads two slots past that. Retraining only
`DFlyHiddenCorrection` (47M parameters) on the drafter's own slot states
raises acceptance; the drafter layers, the embedding and the LM head stay
as they are:

1. Serve the seven-draft configuration above with
   `TPU_HY4_DFLY_DUMP=PREFIX` and send it training prompts. Each step then
   appends its rows' slot states and drafts to `PREFIX.bin` and `PREFIX.idx`
   (43 KB a row).
2. Train on one chip:
   `python scripts/hy4_flash_train_dfly_correction.py --checkpoint DIR --dump PREFIX --out correction.safetensors`.
   It holds out a tenth of the requests and prints their accepted drafts a
   step before and after.
3. Serve with `TPU_HY4_DFLY_WEIGHTS=correction.safetensors`, which loads
   those tensors in place of the checkpoint's.

We dumped 15,369 prompts that none of the measurements use (MBPP,
python_code_instructions_18k_alpaca 0-2999, no_robots train rows outside
the sets below, U-Math), 2.3M rows in 40 minutes at concurrency 32 and
48, and trained one epoch at learning rate 1.5e-4. On the held-out
requests, a step's accepted drafts rose from 1.65 to 1.86; a fifth of the
data gave less than half of that gain.

Measured on 2026-12-23 at commit `b6d85a69`, seven drafts with adaptive
skipping, the retrained correction against the checkpoint's, both started
from the same commit (TPOT and tokens a step, paired per request):

| Prompts | Tokens a step, c1 | TPOT c1 / c8 |
| :--- | ---: | ---: |
| HumanEval 100-163 | +3.0 % | -2.4 % / -2.3 % |
| no_robots Coding (two sets) | +3.0 to +3.8 % | -1.6 to -2.6 % / -2.4 to -2.7 % |
| no_robots Extract as JSON (two sets) | +5.4 to +6.1 % | -0.9 to -5.1 % / -1.4 to -1.8 % |
| no_robots Generation (two sets) | +6.2 to +6.5 % | -3.7 to -6.7 % / -4.5 to -5.1 % |
| Spec-Bench math reasoning | +8.1 % | -6.6 % / -6.7 % |
| Spec-Bench, the other 5 groups | -0.7 to +4.3 % | -4.0 to +1.0 % / -2.6 to +2.2 % |

Greedy outputs at concurrency 1 were the checkpoint correction's on every
prompt.

### Second path at concurrency 1

With `TPU_HY4_DFLY_TREE=1`, a step that verifies one greedy request also
verifies a second draft path. The path follows the chain up to the depth
where the drafter's runner-up token is likeliest to take over, by its own
estimate `prod_{i < j} p_i * q_j`, then takes the runner-up and the
drafter's greedy continuation of it. Its drafts whose survival estimate is
below `TPU_HY4_DFLY_TREE_CUT` (0.05) become skipped tokens, and a step with
no such branch verifies one path only. The drafter drafts the branch in its
chain passes as one extra row.

The target verifies the path as a second request in the same 16-token
bucket. Its block table maps the request's newest KV page to the null
block, which the forward first fills with a copy of that page
(`kernels/page_copy.py`). When the second path accepts more drafts, its
rows replace the first path's, and the next forwards copy the page back.

Measured on 2026-12-23 at commit `17b6189a` with seven drafts, adaptive
skipping and the retrained correction, against the same configuration with
the second path off (commit `2c9d643a`), on the prompts of the table below
(TPOT and tokens a step, paired per request):

| Prompts | Tokens a step, c1 | TPOT c1 / c8 |
| :--- | ---: | ---: |
| HumanEval 100-163 | +5.0 % | +0.5 % / +1.3 % |
| no_robots Coding (two sets) | +11.3 to +11.9 % | -3.3 to -3.4 % / -0.1 to +2.0 % |
| no_robots Extract as JSON (two sets) | +8.5 to +10.0 % | -0.8 to -2.7 % / -2.0 to +2.0 % |
| no_robots Generation (two sets) | +10.2 to +10.9 % | -3.2 to -3.9 % / +2.3 to +3.1 % |
| Spec-Bench, 6 groups | +10.2 to +12.0 % | -2.5 to -4.1 % / +1.4 to +4.7 % |

Greedy outputs at concurrency 1 were the single path's on every prompt.
A second-path step costs about 0.6 ms at concurrency 1: the MoE work of the
branch's tokens, the second request's sliding-window attention and the
drafter's extra row. At concurrency 8 the second path runs only once one
request is left, and TPOT rose by up to 4.7 %, so set it for single-stream
serving only.

A second-path step costs more at long contexts (0.50 ms at 1k tokens, 1.03
ms at 32k), so two settings limit where the path runs. Both default to the
behavior above.

- `TPU_HY4_DFLY_TREE_MAX_CONTEXT` (tokens; 0 sets no limit) turns the path
  off for a request with a longer context. Its steps then run the draft
  bucket's plain program, which compiles at warm-up next to the program
  with the branch row.
- `TPU_HY4_DFLY_TREE_COST`, `TPU_HY4_DFLY_TREE_COST_PER_1K` and
  `TPU_HY4_DFLY_TREE_NODE_COST` give the path's cost as fractions of a
  step: a fixed part, a part per 1,024 tokens of context and a part per
  branch draft. The drafter then keeps a branch only where the expected
  extra tokens pay for that cost.

Measured on 2026-12-23 at commit `23148c10` with
`TPU_HY4_DFLY_TREE_MAX_CONTEXT=4096`, against the second path off from the
same commit, concurrency 1, greedy. The prompt sets are 40 rows each that
no tuning or training used. The sonnet rows are 8 `vllm bench serve`
slices each, with 512 output tokens (1,024 for 3.5k, whose requests cross
4,096 tokens).

| Prompts | Tokens a step | TPOT (paired per request; sonnet: median) |
| :--- | ---: | ---: |
| Python code instructions (alpaca rows 6000-6039) | +10.2 % | -1.7 % |
| XSum test summaries (rows 2000-2039) | +11.2 % | -3.5 % |
| WMT16 German to English (rows 2000-2039) | +12.3 % | -4.4 % |
| MMLU-Pro test, answers with reasons (40 rows) | +11.0 % | -3.4 % |
| sonnet 3.5k / 1k | +5.0 % | +0.5 % |
| sonnet 8k / 512 | 0.0 % | -1.7 % |
| sonnet 16k / 512 | -0.2 % | +0.2 % |
| sonnet 32k / 512 | 0.0 % | +0.3 % |

Greedy outputs were the single path's on all 192 requests. Without the
limit, the second path raised the median TPOT by 3.2 % at 8k and 7.1 % at
32k on other sonnet slices. The costs 0.053, 0.0024 and 0.013 (commit
`7c4bca4f`, 100 rows a set) cut those to 0.0 % and 3.1 %, and changed
TPOT on the four prompt sets by -0.2 to +0.3 % against the path without
costs.

`kernels/page_copy.py` declares its pools in HBM (`8738d399`), so that XLA
doesn't move the caches that fit into VMEM through it around each copy.
On fresh prompts at concurrency 8, that moved the second-path mode's
paired TPOT by 0.992 to 1.003 times, and the second path still costs 1.2
to 2.4 % TPOT there
([Before and after on standard tasks](#before-and-after-on-standard-tasks)).
The second path refuses SparseCore DSA compaction in its 16-token programs
(`TPU_HY4_DSA_SC_COMPACT_MIN_TOKENS` at 16 or below; `e3af5ecc`): with
both, the outputs on 16k sonnet slices degenerated from their first
tokens.

### Speeds of the recommended configuration

Measured on 2026-12-23 at commit `2c9d643a`, one server start: seven drafts
with adaptive skipping and the retrained correction
(`TPU_HY4_DFLY_SKIP_DRAFTS=1 TPU_HY4_DFLY_SKIP_BELOW=0
TPU_HY4_DFLY_WEIGHTS=correction.safetensors`), greedy, `no_think`, up to
1,024 output tokens, 100 prompts a set (64 for HumanEval). Output tok/s
counts all requests together. TTFT and TPOT are per-request medians.

| Prompts | c1 tok/s | c1 TTFT ms | c1 TPOT ms | c8 tok/s | c8 TTFT ms | c8 TPOT ms | Tokens a step, c1 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| HumanEval 100-163 | 812 | 30 | 1.07 | 3,047 | 52 | 2.26 | 6.70 |
| no_robots Coding, set 1 | 542 | 26 | 1.80 | 2,040 | 45 | 3.64 | 3.84 |
| no_robots Coding, set 2 | 531 | 24 | 1.84 | 2,010 | 45 | 3.68 | 3.72 |
| no_robots Extract as JSON, set 1 | 572 | 34 | 1.32 | 1,736 | 62 | 3.45 | 5.27 |
| no_robots Extract as JSON, set 2 | 593 | 34 | 1.29 | 1,840 | 61 | 3.23 | 5.42 |
| no_robots Generation, set 1 | 319 | 23 | 3.21 | 1,317 | 39 | 5.94 | 2.08 |
| no_robots Generation, set 2 | 320 | 23 | 3.19 | 1,348 | 38 | 5.87 | 2.09 |
| Spec-Bench math reasoning | 642 | 25 | 1.47 | 2,568 | 43 | 2.86 | 4.76 |
| Spec-Bench translation | 410 | 24 | 2.39 | 1,699 | 40 | 4.43 | 2.85 |
| Spec-Bench summarization | 394 | 44 | 2.39 | 1,453 | 60 | 4.99 | 2.88 |
| Spec-Bench QA | 373 | 22 | 2.67 | 1,480 | 39 | 5.10 | 2.49 |
| Spec-Bench RAG | 416 | 45 | 2.05 | 1,302 | 60 | 4.52 | 3.13 |
| Spec-Bench MT-bench | 430 | 24 | 2.07 | 1,679 | 43 | 4.05 | 2.91 |

Long inputs were measured on 2026-12-21 at commit `04ac55fd`, with five
drafts and the checkpoint's correction, served with
`--max-model-len 34816`: `vllm bench serve` on random rows with
`--temperature 0` and 1,024 output tokens.

| Input / output | c1 tok/s | c1 TTFT ms | c1 TPOT ms | c8 tok/s | c8 TTFT ms | c8 TPOT ms | Tokens a step, c1 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1k / 1k | 777 | 46 | 1.29 | 2,500 | 76 | 2.64 | 5.27 |
| 8k / 1k | 621 | 330 | 1.23 | 1,585 | 582 | 4.14 | 5.23 |
| 16k / 1k | 463 | 702 | 1.61 | 1,092 | 1,412 | 4.94 | 4.77 |
| 32k / 1k | 344 | 1,558 | 1.32 | 572 | 4,076 | 8.34 | 5.41 |

A concurrency sweep of the final configuration was measured on 2026-12-24 at
commit `4b1e5712`, one server start (`scripts/hy4_flash/dfx/pareto_drive.sh`):
seven drafts with adaptive skipping, the retrained correction and the second
path up to 4,096-token contexts (`TPU_HY4_DFLY_TREE=1
TPU_HY4_DFLY_TREE_MAX_CONTEXT=4096`), greedy tokens from the vocabulary
shards (`TPU_GREEDY_TOP_TOKENS=1`) and split iHC streams
(`TPU_HY4_SEQUENCE_PARALLEL=1`), with `--max-model-len 34816` and
`--max-num-seqs 128`. The sonnet rows are `vllm bench serve` on slices of
vLLM's `sonnet.txt` (from `create_txt_slices_dataset`, raw text without the
chat template), greedy, 1,024 output tokens with `--ignore-eos`, and 4
requests per concurrency slot (at least 16). Each slice file holds 320
prompts, so the 512 requests at concurrency 128 repeat 192 of them. Prefix
caching was off, so a repeat costs the same as a new prompt. Spec-Bench is 80
of its prompts at concurrency 1 and all 480 at 32 (13 categories), with
`no_think` and up to 512 tokens. The reasoning rows are Spec-Bench's math
reasoning with `reasoning_effort=high`, up to 4,096 tokens. TTFT and TPOT are
per-request medians. Per user is 1,000 / median TPOT. Total tok/s counts the
input and output tokens of all requests over the run, and output tok/s
counts the output tokens only, both for the whole v6e-8.

| Prompts | Concurrency | TTFT ms | TPOT ms | Per user tok/s | Total tok/s | Output tok/s | Tokens a step |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| sonnet 1k / 1k | 1 | 45 | 1.63 | 612 | 1,162 | 581 | 4.57 |
| sonnet 1k / 1k | 2 | 56 | 1.49 | 669 | 2,264 | 1,132 | 5.30 |
| sonnet 1k / 1k | 4 | 65 | 2.10 | 477 | 3,094 | 1,547 | 4.79 |
| sonnet 1k / 1k | 8 | 76 | 2.63 | 380 | 5,019 | 2,509 | 4.87 |
| sonnet 1k / 1k | 16 | 91 | 3.62 | 276 | 7,149 | 3,575 | 4.70 |
| sonnet 1k / 1k | 32 | 125 | 4.75 | 211 | 10,571 | 5,286 | 4.70 |
| sonnet 1k / 1k | 64 | 195 | 6.70 | 149 | 15,414 | 7,707 | 4.66 |
| sonnet 1k / 1k | 96 | 1,696 | 8.13 | 123 | 16,732 | 8,366 | 4.63 |
| sonnet 1k / 1k | 128 | 5,234 | 8.19 | 122 | 16,960 | 8,480 | 4.67 |
| sonnet 8k / 1k | 1 | 303 | 1.61 | 621 | 4,676 | 520 | 4.43 |
| sonnet 8k / 1k | 2 | 328 | 1.97 | 508 | 7,105 | 789 | 4.49 |
| sonnet 8k / 1k | 4 | 348 | 2.86 | 350 | 9,635 | 1,071 | 4.33 |
| sonnet 8k / 1k | 8 | 372 | 4.69 | 213 | 12,508 | 1,390 | 4.16 |
| sonnet 8k / 1k | 16 | 795 | 6.10 | 164 | 17,334 | 1,926 | 4.52 |
| sonnet 8k / 1k | 32 | 3,595 | 8.70 | 115 | 20,535 | 2,282 | 4.36 |
| sonnet 8k / 1k | 64 | 16,974 | 9.02 | 111 | 20,900 | 2,322 | 4.35 |
| sonnet 8k / 1k | 96 | 30,488 | 9.10 | 110 | 21,151 | 2,350 | 4.32 |
| sonnet 8k / 1k | 128 | 43,985 | 8.84 | 113 | 21,482 | 2,387 | 4.43 |
| sonnet 16k / 1k | 1 | 641 | 1.43 | 698 | 7,341 | 432 | 4.44 |
| sonnet 16k / 1k | 2 | 680 | 2.40 | 416 | 10,105 | 594 | 4.24 |
| sonnet 16k / 1k | 4 | 719 | 3.43 | 292 | 13,811 | 812 | 4.60 |
| sonnet 16k / 1k | 8 | 862 | 5.93 | 169 | 16,343 | 961 | 3.97 |
| sonnet 16k / 1k | 16 | 3,101 | 7.47 | 134 | 21,252 | 1,250 | 4.62 |
| sonnet 16k / 1k | 32 | 15,161 | 8.23 | 121 | 21,756 | 1,280 | 4.62 |
| sonnet 16k / 1k | 64 | 39,621 | 8.73 | 115 | 21,706 | 1,277 | 4.29 |
| sonnet 16k / 1k | 96 | 65,056 | 8.71 | 115 | 21,883 | 1,287 | 4.27 |
| sonnet 16k / 1k | 128 | 90,127 | 8.92 | 112 | 21,910 | 1,289 | 4.26 |
| sonnet 32k / 1k | 1 | 1,445 | 1.29 | 776 | 11,446 | 347 | 5.48 |
| sonnet 32k / 1k | 2 | 1,526 | 2.58 | 388 | 14,536 | 440 | 5.38 |
| sonnet 32k / 1k | 4 | 1,614 | 4.82 | 207 | 18,168 | 551 | 5.65 |
| sonnet 32k / 1k | 8 | 5,140 | 6.79 | 147 | 21,051 | 638 | 5.98 |
| sonnet 32k / 1k | 16 | 16,665 | 7.05 | 142 | 21,377 | 648 | 5.74 |
| sonnet 32k / 1k | 32 | 41,367 | 7.00 | 143 | 21,457 | 650 | 5.64 |
| sonnet 32k / 1k | 64 | 91,399 | 7.02 | 142 | 21,474 | 651 | 5.58 |
| sonnet 32k / 1k | 96 | 141,632 | 6.99 | 143 | 21,460 | 650 | 5.49 |
| sonnet 32k / 1k | 128 | 191,731 | 6.96 | 144 | 21,566 | 654 | 5.71 |
| Spec-Bench | 1 | 26 | 2.18 | 458 | 735 | 438 | 3.27 |
| Spec-Bench | 32 | 74 | 7.25 | 138 | 6,759 | 3,909 | 2.96 |
| math reasoning, thinking on | 1 | 26 | 1.80 | 555 | 682 | 524 | 4.06 |
| math reasoning, thinking on | 8 | 41 | 3.56 | 281 | 2,584 | 1,922 | 3.58 |

![Total tok/s against tok/s per user, sonnet 1k to 32k input](../../../../docs/assets/hy4_flash/sonnet_pareto_total.png)

![Output tok/s against tok/s per user, sonnet 1k to 32k input](../../../../docs/assets/hy4_flash/sonnet_pareto_output.png)

`scripts/hy4_flash/sweep_tables.py P128S` makes the table and the plot
points, and `scripts/hy4_flash/plot_pareto.py` draws the plots. A filled
marker is on the Pareto front of its input length: no other concurrency of
that length is faster on both axes.

The KV cache holds 303,104 tokens, enough for about 33 requests of
8k / 1k, 17 of 16k / 1k or 9 of 32k / 1k. Past those counts, the other
requests wait: output tok/s stays at 2,282 to 2,387, 1,250 to 1,289 and
648 to 654, and TTFT includes the wait. At 1k / 1k c96 and c128, the
requests' verify rows and the prefill chunks fill each 1,024-token step, and
TTFT rises to 1.7 s and 5.2 s.

At concurrency 1 the split iHC streams run only in the 1,024-token prefill.
They cut the median TTFT from 47.6 to 44.6 ms, and the new rounding changes
the text: 1 of 64 sonnet 1k / 1k outputs stayed the same. The drafter then
drafts other text. On those 64 prompts it kept 4.86 tokens a step and made
625 output tok/s, against 5.01 and 646 without the split (commit
`4b1e5712` with the second path and `TPU_GREEDY_TOP_TOKENS=1`, one server
start each). The split was slower on 36 of the 64 requests (sign test
p = 0.38). The table's concurrency-1 row comes from 16 of these prompts.

Steps of 2,048 tokens don't raise the peak. At the default HBM share, the
rejection sampler's precompile runs out of HBM: one f32 copy of the
`[2048, 120832]` verify logits takes 944 MiB. With
`--max-num-batched-tokens 2048 --gpu-memory-utilization 0.85` the server
starts, and 1k / 1k gives 6,174, 6,763 and 6,842 output tok/s at
concurrency 64, 128 and 256. With 1,024-token steps the same commit
(`6900b2ea`) gives 6,626, 7,095 and 7,326
(`scripts/hy4_flash/dfx/sonnet_points.sh`). Step time grows with the step's
tokens.

From about 100 concurrent 1k / 1k requests, five drafts with the
checkpoint's correction make more output tok/s than seven: each request's
6-token window leaves more of the 1,024-token step to prefill, so more
requests run (104 against 87 at c128) and they wait less for their first
token. Each runs slower. Measured on 2026-12-26 at commit `5dee8664`, one
server start each, with the final configuration's other settings
(`K=5 ENV_EXTRA="... TPU_HY4_DFLY_WEIGHTS=" dfx/sonnet_points.sh` for five
drafts):

| Drafts | Concurrency | TTFT ms | TPOT ms | Per user tok/s | Output tok/s | Tokens a step |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| 7, retrained correction | 64 | 190 | 5.98 | 167 | 8,319 | 4.72 |
| 7, retrained correction | 96 | 1,540 | 7.27 | 138 | 9,366 | 4.70 |
| 7, retrained correction | 128 | 4,719 | 7.27 | 138 | 9,509 | 4.67 |
| 5, checkpoint's correction | 64 | 168 | 6.82 | 147 | 7,739 | 4.14 |
| 5, checkpoint's correction | 96 | 423 | 8.37 | 119 | 9,400 | 4.21 |
| 5, checkpoint's correction | 128 | 2,615 | 8.56 | 117 | 10,060 | 4.21 |
| 6, retrained correction | 64 | 170 | 6.41 | 156 | 8,140 | 4.44 |
| 6, retrained correction | 96 | 751 | 7.64 | 131 | 9,605 | 4.50 |
| 6, retrained correction | 128 | 3,679 | 7.67 | 130 | 9,987 | 4.50 |

Six drafts sit between them. At concurrency 96 they make more output tok/s
than five or seven. At 128 they make about 1% less than five drafts, and
each request runs 11% faster. The six-draft rows are from commit
`170c3bff` (`K=6 dfx/sonnet_points.sh`). A second start made 9,612 and
9,965 tok/s at concurrency 96 and 128. The checkpoint's correction made
9,438 and 9,998.

vLLM's batch-size schedule can't combine them on one server. Its window
plan gives each token bucket one window length, so with
`[[1, 64, 7], [65, 256, 5]]` the 1,024-token bucket verifies 6-token
windows, and mixed steps of up to 64 requests pad to a larger program:
7,178, 8,705 and 9,622 output tok/s at concurrency 64, 96 and 128.

With the second path on (measured on 2026-12-23 at commit `deb28ac7` with
`--max-model-len 34816`), concurrency 1:

| Prompts | Output tok/s | TTFT ms | TPOT ms | Tokens a step |
| :--- | ---: | ---: | ---: | ---: |
| sonnet 1k / 1k | 640 | 48 | 1.33 | 5.10 |
| sonnet 8k / 1k | 541 | 326 | 1.54 | 5.27 |
| sonnet 16k / 1k | 424 | 689 | 1.60 | 5.06 |
| sonnet 32k / 1k | 325 | 1,537 | 1.39 | 6.00 |
| Spec-Bench | 435 | 26 | 2.17 | 3.29 |
| math reasoning, thinking on | 514 | 26 | 1.79 | 3.98 |

The second path adds 6 to 12 % tokens a step. Each of its steps takes 0.47
to 0.55 ms longer at short contexts and 1.03 ms longer at 32k, so it is
slower on the sonnet rows from 8k on.

### Prefix caching on Claude Code sessions

Measured on 2026-12-24 at commit `b2bb15dc`, two server starts
(`scripts/hy4_flash/dfx/agentic_drive.sh`): seven drafts with adaptive
skipping and the retrained correction, without the second path, with
`--max-model-len 131072 --max-num-seqs 64`, prefix caching off and then on.
The KV cache holds 304,128 tokens. The host-offload rows serve commit
`6900b2ea` (`scripts/hy4_flash/dfx/offload_drive.sh`) with prefix caching
and vLLM's KV connector `TPURaidenOffloadingConnector`, which keeps the
blocks the device cache evicts in a 600 GB host store over the 8 ranks. The
store can't be emptied, so each of its points gets a new server. That commit
also speeds up long-context decode
([Long-context decode at low concurrency](#long-context-decode-at-low-concurrency)).

The requests replay SemiAnalysis's Claude Code traces
(`semianalysisai/cc-traces-weka-062126`). Each trace's main agent stream is
one session; subagent requests aren't replayed. 85 of the 393 traces fit
131,072 tokens. A prompt is its trace's hash blocks in order, each block 64
tokens from a pool of vLLM's own Python files, so the turns of a session
share the prefixes the trace records. Each request asks for its recorded
output length, greedy, with `ignore_eos`. Each concurrency slot starts a
session at a seeded turn between 25 % and 75 % of its turns, sends the
turns back to back without think time, then takes the next session. A point
starts requests for 600 s and ends when the last one finishes. The caching
run empties the prefix cache before each point. Per user is 1,000 / median
TPOT. Device cache hits and host hits are the shares of input tokens served
from the device's prefix cache and from the host store.

| Prefix caching | Concurrency | Requests | Mean input tokens | TTFT ms | TPOT ms | Per user tok/s | Total tok/s | Output tok/s | Device cache hits | Host hits | Tokens a step |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| off | 1 | 87 | 76,876 | 5,498 | 2.63 | 380 | 11,143 | 86 | 0.0 % | 0.0 % | 4.27 |
| off | 2 | 92 | 79,151 | 7,777 | 8.06 | 124 | 12,132 | 93 | 0.0 % | 0.0 % | 4.30 |
| off | 4 | 98 | 79,163 | 15,233 | 15.83 | 63 | 12,778 | 109 | 0.0 % | 0.0 % | 4.28 |
| off | 8 | 102 | 79,495 | 40,670 | 15.50 | 65 | 12,499 | 113 | 0.0 % | 0.0 % | 4.17 |
| off | 16 | 108 | 76,295 | 93,615 | 10.71 | 93 | 12,156 | 156 | 0.0 % | 0.0 % | 4.44 |
| off | 32 | 130 | 73,318 | 182,347 | 10.40 | 96 | 12,069 | 175 | 0.0 % | 0.0 % | 4.24 |
| on | 1 | 207 | 83,262 | 214 | 2.76 | 362 | 28,110 | 313 | 90.6 % | 0.0 % | 4.32 |
| on | 2 | 271 | 80,311 | 234 | 3.99 | 251 | 35,247 | 408 | 90.6 % | 0.0 % | 4.09 |
| on | 4 | 152 | 82,512 | 8,421 | 9.45 | 106 | 20,471 | 190 | 52.3 % | 0.0 % | 4.26 |
| on | 8 | 101 | 79,966 | 42,698 | 15.67 | 64 | 12,455 | 113 | 0.0 % | 0.0 % | 4.16 |
| on | 16 | 106 | 76,592 | 93,499 | 12.95 | 77 | 12,000 | 154 | 0.0 % | 0.0 % | 4.18 |
| on | 32 | 129 | 73,166 | 183,576 | 10.77 | 93 | 12,139 | 177 | 0.0 % | 0.0 % | 4.02 |
| on, host offload | 1 | 231 | 82,147 | 204 | 2.32 | 432 | 31,851 | 357 | 90.5 % | 0.0 % | 4.24 |
| on, host offload | 2 | 319 | 79,941 | 239 | 3.06 | 327 | 42,640 | 551 | 90.5 % | 0.0 % | 4.31 |
| on, host offload | 4 | 378 | 80,084 | 1,223 | 4.13 | 242 | 50,655 | 597 | 47.4 % | 42.8 % | 4.16 |
| on, host offload | 8 | 384 | 79,166 | 7,946 | 4.18 | 239 | 49,172 | 598 | 0.0 % | 89.1 % | 4.46 |
| on, host offload | 16 | 337 | 78,706 | 20,142 | 4.15 | 241 | 43,159 | 572 | 0.0 % | 87.3 % | 4.25 |
| on, host offload | 32 | 371 | 77,217 | 40,390 | 4.44 | 225 | 43,766 | 492 | 0.0 % | 84.5 % | 4.08 |

![Total tok/s against tok/s per user, Claude Code sessions](../../../../docs/assets/hy4_flash/agentic_pareto_total.png)

![Output tok/s against tok/s per user, Claude Code sessions](../../../../docs/assets/hy4_flash/agentic_pareto_output.png)

`scripts/hy4_flash/agentic_tables.py AGOFF AGON OFF4` makes the table and
the plot points.

Without caching, every turn prefills its whole history, 73,000 to 79,000
tokens on average, and the server stays near 12,000 total tok/s from
concurrency 2 on. With caching at concurrency 1 and 2, 91 % of the input
tokens come from the cache, TTFT is 0.21 to 0.23 s, and total tok/s is 2.5
and 2.9 times the uncached runs. At concurrency 4, four sessions need about 330,000 tokens of
KV cache and the cache holds 304,128, so the sessions evict each other's
blocks and the hit rate drops to 52 %. From concurrency 8 on, a waiting
turn's history is gone before it runs, and the results equal the uncached
runs.

A cache hit covers whole 1,024-token blocks, so each turn recomputes up to
1,023 tokens of its history along with its new tokens. In a check replay of
22 turns from 3 sessions, one at a time with up to 128 tokens each, the
greedy outputs with caching on equal those with caching off.

With host offload, the blocks the device evicts stay in host memory, and a
later turn loads its history back from there. At concurrency 4 to 32, 84 to
90 % of the input tokens come from the device cache or the host store.
Total tok/s is 43,000 to 51,000: 2.5 times the device-only caching run at
concurrency 4, and 3.6 to 3.9 times from concurrency 8 on. Median TPOT stays
at 4.1 to 4.4 ms. From concurrency 8 on, TTFT is mostly the wait for KV
cache space: at about 80,000 tokens a session, the device runs three or four
sessions at a time. At concurrency 1 and 2 the device cache holds every
history and the host store serves nothing; the lower TPOT there comes from
the long-context decode change in `6900b2ea`. A 300 GB store (1,362 blocks
of 1,024 tokens) served the concurrency 32 sessions no hits, as their
histories needed about 2.4 million tokens.

The IndexPool caches move with each block (the `connector_kv_caches` runner
hook). In a check replay that empties the device cache before each of the 22
turns (`agentic_replay.py --check-evict`, on commit `c6679fe8`), 84 % of the
input tokens came from the host store, and the greedy outputs equal those of
the caching run without offload. `scripts/hy4_flash/dfx/offload_drive.sh`
holds the connector's settings.

### Long-context decode at low concurrency

Measured on 2026-12-24, two server starts
(`scripts/hy4_flash/dfx/probe_drive.sh`): seven drafts with adaptive
skipping and the retrained correction, prefix caching on,
`--max-model-len 131072 --max-num-seqs 128`, before and after commit
`6900b2ea`. That commit changes two things in the DSA layers:

- The SparseCores compact the verify window of a single request too
  (`TPU_HY4_DSA_SC_COMPACT_MIN_TOKENS` now defaults to 16, or 32 with the
  second path). Before, a step of one or two requests streamed every KV block
  of the context through the verify call.
- The IndexPool selection packs its chosen groups one 128-word tile at a
  time. One selection call takes 71.0 µs at 70k tokens of context (was 83.4)
  and 115.4 µs at 126k (was 152.8), with the same output words.

| Workload | Concurrency | Before | After |
| :--- | ---: | ---: | ---: |
| Claude Code replay, tok/s per user | 1 | 379 | 451 |
| Claude Code replay, total tok/s | 1 | 35,387 | 37,973 |
| Claude Code replay, tok/s per user | 4 | 135 | 159 |
| Claude Code replay, total tok/s | 4 | 26,075 | 27,674 |
| sonnet 1k / 1k, output tok/s | 1 | 606 | 616 |
| sonnet 1k / 1k, output tok/s | 64 | 6,528 | 6,629 |
| sonnet 8k / 1k, output tok/s | 1 | 487 | 491 |

The Claude Code rows replay the sessions of the previous section for 300 s.
In a profile of a 70k-token cached context at concurrency 1, the device time
of a decode step fell from 9.0 to 7.1 ms. A step at 1k tokens of context
takes 6.1 ms. The sonnet c1 outputs are identical (160 of 160). The
long-context outputs at concurrency 1 now take the compacted path, which
batches of four or more requests already took. Before the change, the server
gave different greedy outputs for the same 22 turns sent alone and in
batches of four identical copies (`dfx/batchvar_drive.sh`).

## Reproducing the measurements

`scripts/hy4_flash/` holds the scripts behind the results above: the
serving commands, the smoke test, the accuracy harness, the benchmark
drivers, the standard-task client and its scoring, the prompt-set builders
and each experiment's driver. Its `prepare_data.sh` downloads the datasets
at the revisions these measurements used and builds every prompt set, and
its README maps each section of this file to its scripts.

## Limitations

- Prefix caching shares whole 1,024-token KV blocks: a cache hit recomputes
  up to 1,023 tokens of the cached context.
- Past about 125k tokens of `--max-model-len`, the SparseCores' IndexPool
  key rows don't fit in their shared SPMEM, and the TensorCore selects every
  block.
- A server with `--max-model-len 131072` and the second path
  (`TPU_HY4_DFLY_TREE=1`) halted the TPU in its precompile. Serve long
  contexts without the second path, which runs only up to 4,096-token
  contexts anyway.
- No pipeline, data or context parallelism. DFly is the only speculative
  method, its drafts are greedy, and its confidence head (adaptive
  verification) is not run.
- The IndexPool caches live outside the MLA KV cache spec; the
  `kv_cache_budget` runner hook sets aside their share (about 12.5 % of the
  KV budget at TP8). The host KV offload moves them with their blocks;
  disaggregated serving doesn't cover them.
- The 30 sliding-window layers keep the whole context in the KV cache,
  though they read only its last 512 tokens, so the cache holds 304,128
  tokens at `--max-model-len 131072`.
