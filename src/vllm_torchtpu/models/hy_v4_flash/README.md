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

```bash
vllm serve tencent/Hy4-flash-FP8 \
  --tensor-parallel-size 8 --enable-expert-parallel \
  --kv-cache-dtype fp8 --no-enable-prefix-caching \
  --max-model-len 10240 --max-num-batched-tokens 1024 --max-num-seqs 64 \
  --num-gpu-blocks-override 256
```

`examples/hy4_flash_chat.py` is an interactive chat client for the server
(`/think` toggles `reasoning_effort` between `no_think` and `high`).

## Limitations

- Async scheduling and prefix caching are off: Engram reads the full token
  history of each request on the host before every step.
- No pipeline, data or context parallelism, and no speculative decoding (the
  checkpoint's DFly draft is not loaded).
- `--num-gpu-blocks-override` is needed until the memory profile accounts for
  the sparse attention workspace (the IndexPool side caches add about 12 %
  to the KV cache).
