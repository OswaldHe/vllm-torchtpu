# Tencent Hy4-Flash (`hy_v4_flash`)

Self-contained TPU model directory for the text backbone of
[`tencent/Hy4-flash-FP8`](https://huggingface.co/tencent/Hy4-flash-FP8)
(`HYV4FlashForConditionalGeneration`, `model_type` `hy_v4_flash`), ported
from upstream vLLM's CUDA-only `vllm/models/hy_v4_flash`.

- **Support tier**: `Experimental`
- **Modalities**: text only. The vision tower (`vit.*`) and the DFly draft
  layers (`model.dfly_layers.*`) in the checkpoint are skipped.

## Directory Layout

- `config.py`: `HYV4FlashConfig` (the checkpoint's top-level config; vLLM
  0.34 has no `hy_v4_flash` config) and `TPUHYV4FlashConfig`, which turns off
  async scheduling and prefix caching, rejects unsupported parallelism, and
  picks the TensorCore sparse-MLA cache layout on chips without a 16-lane
  SparseCore (v6e).
- `attention.py`: gated MLA with learnable sinks on every layer. All layers
  use the TPU sparse MLA kernel: sliding-window layers attend to their last
  512 positions, DSA layers to the positions IndexPool selects. The sink
  scales the latent output by `sigmoid(lse - sink)` before `W_UV`.
- `indexer.py`: IndexPool in JAX: per-token keys, 4-token group pooling,
  RoPE + Hadamard + power-of-two FP8 scoring, top-511 groups plus the
  unfinished tail (2,048 positions). Its key caches are side buffers addressed
  by the MLA block table.
- `engram.py`: hashed n-gram embeddings. The four ~32 GB tables stay in host
  memory, split across TP ranks by hash head; `hooks.py` hashes each step's
  tokens on the host and copies the gathered rows to the device.
- `model.py`: iHC residual streams (4), dense layer 0, latent MoE layers
  (512 experts, top-16, clamped SwiGLU, shared expert), weight loading.
- `hooks.py`: runner hooks (`ModelHooks`): Engram host inputs and IndexPool
  cache allocation.

## Serving

On a TPU v6e-8:

```bash
vllm serve tencent/Hy4-flash-FP8 \
  --tensor-parallel-size 8 --enable-expert-parallel \
  --kv-cache-dtype fp8 --no-enable-prefix-caching \
  --max-model-len 10240 --max-num-batched-tokens 1024 --max-num-seqs 64
```

`examples/hy4_flash_chat.py` is an interactive chat client for the server
(`/think` toggles `reasoning_effort` between `no_think` and `high`).

On v6e, which has no FP8 MXU path, the dense FP8 linears (`q_b_proj`,
`linear_gate`, `o_proj`) load dequantized to bf16; XLA runs FP8-weight
matmuls there at under 100 GB/s, which cost 5.7 of 15.7 ms per decode step.
The routed experts stay FP8 (`gmm_v2`).

### Performance (v6e-8, TP8 + EP, `vllm bench serve`, random data)

The setup was the one above, with `--num-gpu-blocks-override 240` and
`--ignore-eos`. TTFT, TPOT and E2E are medians.

| Input / output | Concurrency | Requests | Output tok/s | Total tok/s | TTFT (ms) | TPOT (ms) | E2E (s) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1k / 1k | 1 | 6 | 111 | 223 | 234 | 8.8 | 9.2 |
| 1k / 1k | 8 | 32 | 614 | 1228 | 823 | 12.3 | 13.3 |
| 1k / 1k | 32 | 128 | 1261 | 2522 | 826 | 24.5 | 25.8 |
| 1k / 1k | 64 | 256 | 1670 | 3341 | 828 | 37.3 | 39.0 |
| 8k / 1k | 1 | 4 | 86 | 772 | 1776 | 9.9 | 11.9 |
| 8k / 1k | 8 | 32 | 300 | 2697 | 2613 | 24.1 | 27.0 |
| 8k / 1k | 16 | 64 | 383 | 3449 | 2614 | 38.8 | 42.4 |
| 8k / 1k | 32 | 96 | 403 | 3631 | 13049 | 60.0 | 74.6 |

With 240 blocks of 1,024 tokens, the KV cache holds 26 requests of 8k / 1k,
so at concurrency 32 some requests queue (see the TTFT). The default sizing
(no override) gives 287 blocks, or 31 such requests: at 8k / 1k, concurrency
32, it reached 425 output tok/s with a 4.2 s median TTFT.

Prefill is dominated by the sparse MLA kernel's per-token KV gather
(`sc_dsa_gather`, about 44 % of an 8k prefill): every query token gathers
its 512 (sliding-window) or 2,048 (DSA) positions.

### Accuracy (v6e-8, `reasoning_effort=no_think`)

| Benchmark | Protocol | Score | Model card (Base) |
| :--- | :--- | ---: | ---: |
| MMLU-Pro | 12,032 questions, 5-shot CoT, macro / micro | 82.4 / 82.9 | 71.1 (5-shot) |
| ARC-Challenge | 1,172 questions, 0-shot | 96.8 | 95.0 (0-shot) |
| U-MATH | 900 text problems, 0-shot CoT, judged by the served model | 80.3 | 69.8 (5-shot) |

The model card reports these benchmarks for the Base model only, so the
instruct checkpoint scoring above them is expected; a broken port scores far
below. The U-MATH judge saw every `\boxed{}` answer and the problem; an
earlier judge pass that saw only the last box gave 76.7.

## Limitations

- Async scheduling and prefix caching are off: Engram reads the full token
  history of each request on the host before every step.
- No pipeline, data or context parallelism, and no speculative decoding (the
  checkpoint's DFly draft is not loaded).
- No reasoning parser: in `reasoning_effort=high` mode the reasoning and its
  closing `</think:opensource>` tag arrive in `content`.
- The IndexPool caches live outside the MLA KV cache spec; the
  `kv_cache_budget` runner hook sets aside their share (about 12.5 % of the
  KV budget at TP8). They are not covered by KV offloading or disaggregated
  serving.
