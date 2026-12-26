# Hy4-Flash on a TPU v6e-8: fast single streams, 10,000 tok/s at the peak, and where it pays

This report covers the support of Tencent's
[Hy4-Flash](https://huggingface.co/tencent/Hy4-flash-FP8) in vLLM TPU on one
Cloud TPU v6e-8 VM (8 Trillium chips). The work ran from 2026-12-18 to
2026-12-26 on the branch `hy4-flash-v6e`. All speeds are measured on that one
VM with `vllm bench serve` or with the replay client in
`scripts/hy4_flash/`.

## Summary

- **Single stream.** One request streams at 647 to 826 tok/s per user for
  1k to 32k input tokens (sonnet text, greedy, 1,024 output tokens). An
  earlier build reached 943 tok/s per user on JSON output. The first port
  streamed at 73 tok/s per user.
- **Peak.** 256 requests get 9,843 output tok/s together, and each request
  still streams at 137 tok/s. With five drafts in place of seven, 128
  requests reach 10,060 output tok/s, the highest rate measured. The first
  port gave 1,387 output tok/s at 64 requests.
- **Accuracy.** MMLU-Pro (82.9 to 83.4 micro), ARC-Challenge (96.8 to 96.9)
  and U-MATH (80.3 to 81.7) stay in the same range from the first port
  through the SparseCore build. The later builds were checked with
  ARC-Challenge and a paired MMLU-Pro subset.
- **SparseCores.** Three parts of the default path run on the chip's
  SparseCores: the reads of n-gram embedding rows from host memory, a share
  of the top-k selection for sparse attention, and the gathering of selected
  KV entries. Each one wins by overlap with the TensorCore, and each one has
  a size below which it loses.
- **Speculative decoding.** Six changes to the algorithm of the model's
  drafter (DFly) raised the tokens per step by 15 to 31 % and cut the
  single-stream time per token by 3.7 to 16.3 % against the checkpoint's
  drafter, measured at commit `e3af5ecc` on Dec 24. Greedy outputs were the
  same on all 280 test prompts.
- **Profit.** At OpenRouter's list price for Hy4-Flash ($0.07 input and
  $0.281 output per million tokens), a server on a 3-year commitment
  ($9.76 per hour) earns more than it costs from 64 concurrent requests:
  +$0.64 per server-hour at 64, +$1.99 at 96 and +$2.68 at 256.

![Output tok/s against tok/s per user for five builds](../assets/hy4_flash/report/pareto_1k_builds.png)

*Figure 1. Throughput against interactivity at 1k input / 1k output. Each
line is one build, and each point is one concurrency. The first two builds
ran random prompts and the last three ran sonnet prompts; without
speculation the prompt text doesn't change the speed.*

### Terms

| Term | Meaning |
| :--- | :--- |
| TTFT, TPOT | Time to the first token, and time per output token after it |
| Output tok/s | All output tokens of a run over its duration, for the whole server. For one request it is usually below the per-user speed, because it counts the time to the first token and follows the mean TPOT, where the per-user speed follows the median |
| Sonnet prompts | Slices of vLLM's `sonnet.txt` benchmark text, cut to 1k, 8k, 16k or 32k tokens |
| tok/s per user | 1,000 / median TPOT in ms: the speed one request streams at |
| Step | One forward of the model over every running request. The server batches at most 1,024 tokens in a step |
| Program | A compiled forward for one token count (16, 32, 64, ... 1,024). A step runs the smallest program that fits |
| TensorCore | The chip's main engine: matrix units (MXU), a vector unit (VPU) and a scratch memory (VMEM) |
| SparseCore | A second, smaller engine on the chip for gathers, scatters and copies |
| HBM | The chip's main memory, where weights and the KV cache are |
| DMA | An asynchronous copy between memories, chips or the host |
| XLA, Pallas | XLA is the compiler that runs the model's graph on the TPU. Pallas is the JAX layer for hand-written TPU kernels |
| All-reduce | Summing a tensor's per-chip parts so that every chip has the total. A reduce-scatter leaves each chip one slice of the total, and an all-gather gives every chip all slices |
| MoE | Mixture of experts: each token runs through 16 of a layer's 512 expert MLPs |
| iHC | The model's residual path: four parallel residual streams per token that are mixed around every block |
| Sparse (DSA) layer, IndexPool | An attention layer that reads only selected positions of the context. IndexPool is the part that scores the context and selects them |
| Window (SWA) layer | An attention layer that reads the last 512 tokens |
| Engram | Embeddings of the last 2 or 3 tokens, read from large hashed tables |
| DFly, draft, verify window | The model's built-in drafter for speculative decoding. It proposes draft tokens, and the model verifies a request's last token and its drafts (the verify window) in one forward |

## Contents

1. [Pareto frontier](#1-pareto-frontier)
2. [Speed over time](#2-speed-over-time)
3. [The model, the chip, and GPUs](#3-the-model-the-chip-and-gpus)
4. [Optimizations](#4-optimizations)
5. [SparseCore](#5-sparsecore)
6. [Speculative decoding: changes to the algorithm](#6-speculative-decoding-changes-to-the-algorithm)
7. [Results and evaluation](#7-results-and-evaluation)
8. [Profile analysis](#8-profile-analysis)
9. [Profit analysis](#9-profit-analysis)
10. [Appendix](#appendix)

## 1. Pareto frontier

The plots follow the form of SemiAnalysis's AgentX charts. The x axis is
interactivity: the output tok/s one user sees, 1,000 / median TPOT. The y
axis is throughput for the whole server. A server operator picks a point on
the line: more concurrent requests move it up and to the left.

### Fixed-length prompts

The final configuration (Section 7 lists its settings) was swept from 1 to
256 concurrent requests at 1k input and from 1 to 128 at 8k, 16k and 32k, on
one server start at commit `b2890a2e` on Dec 26.

![Total tok/s against tok/s per user, sonnet 1k to 32k input](../assets/hy4_flash/report/sonnet_pareto_total.png)

![Output tok/s against tok/s per user, sonnet 1k to 32k input](../assets/hy4_flash/report/sonnet_pareto_output.png)

*Figure 2. Total (input + output) and output tok/s against interactivity. A
filled marker is on the Pareto front of its input length.*

| Input / output | Concurrency | TTFT ms | Per user tok/s | Output tok/s | Output tok/s per chip | Total tok/s |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1k / 1k | 1 | 41 | 826 | 715 | 89 | 1,430 |
| 1k / 1k | 2 | 52 | 659 | 1,209 | 151 | 2,419 |
| 1k / 1k | 8 | 74 | 384 | 2,512 | 314 | 5,024 |
| 1k / 1k | 32 | 109 | 209 | 5,260 | 658 | 10,520 |
| 1k / 1k | 64 | 171 | 156 | 8,231 | 1,029 | 16,463 |
| 1k / 1k | 96 | 1,511 | 138 | 9,298 | 1,162 | 18,596 |
| 1k / 1k | 256 | 17,449 | 137 | 9,843 | 1,230 | 19,686 |
| 8k / 1k | 1 | 254 | 726 | 597 | 75 | 5,370 |
| 8k / 1k | 16 | 488 | 162 | 2,034 | 254 | 18,306 |
| 8k / 1k | 32 | 3,186 | 135 | 2,538 | 317 | 22,842 |
| 16k / 1k | 1 | 526 | 647 | 437 | 55 | 7,425 |
| 16k / 1k | 16 | 2,837 | 144 | 1,394 | 174 | 23,704 |
| 32k / 1k | 1 | 1,145 | 824 | 401 | 50 | 13,218 |
| 32k / 1k | 8 | 4,166 | 180 | 760 | 95 | 25,064 |

The appendix has all 38 points.

What the curves show:

- **The right end: high interactivity.** One request gets 647 to 826 tok/s
  per user. At 1k the request makes 715 output tok/s, against 581 in the
  sweep of Dec 24 (+23 %). Two things changed. A step (the mean TPOT times
  the tokens a step keeps) takes 7.20 ms where it took 7.66 ms. And the
  drafter kept 5.30 tokens a step on this point's 16 prompts, against 4.57:
  several changes of Section 4 sum in another order, a few near-tied tokens
  differ, and greedy decoding then writes another text. The 6 % from the
  step is the part that carries over to other prompts.
- **The middle: both.** From 2 to 64 requests the 1k line is close to
  straight on the log axis. Each doubling of the requests costs a fifth to a
  third of the per-user speed and adds 23 to 69 % throughput. At 32 requests
  a user still gets 209 tok/s, above the fastest hosted provider's median
  (204 tok/s, Section 7).
- **The left end: the step is full.** From 96 requests up, every step holds
  1,024 tokens, the most the server batches. A request with 7 drafts takes 8
  of them, and the prefill chunks of arriving requests take the rest. The
  server log shows 80 to 87 requests running at a time while the others
  wait. About 77 of them decode at a time (9,843 output tok/s at a mean
  TPOT of 7.84 ms), and the rest are in their prefill. Throughput stops
  near 9,800 tok/s, per-user speed stops near 138
  tok/s, and only TTFT grows (1.5 s at 96, 17.4 s at 256). The best
  operating point for chat traffic is 64 to 96 requests. A shorter draft
  window moves this end: with five drafts, 128 requests reach 10,060 tok/s
  at 117 tok/s per user (Section 6).
- **Long inputs.** At 8k and more, total tok/s stops at about 25,000 (24,150
  at 8k, 26,211 at 32k). That is the prefill rate: one 1,024-token chunk per
  step, and such a step takes about 41 ms (1,024 / 25,000). On Dec 24 the
  limit was about 21,500. The KV cache holds 260,096 tokens, which is 28
  requests of 8k, 14 of 16k or 7 of 32k. More requests than that wait for
  cache space, so their TTFT grows and nothing else changes.

### Coding-agent sessions (AgentX traces)

AgentX replays recorded coding-agent traffic. We replayed the main-agent
stream of SemiAnalysis's Claude Code traces
(`semianalysisai/cc-traces-weka-062126`): 85 sessions that fit 131,072
tokens, with a mean input of 73,000 to 83,000 tokens a turn. Each
concurrency slot plays one session turn by turn without think time. The
replay ran on the builds of Dec 24 and wasn't repeated on the final one.

![Total tok/s against tok/s per user, Claude Code sessions](../assets/hy4_flash/agentic_pareto_total.png)

*Figure 3. The same axes for the session replay, with prefix caching off,
on, and on with host KV offload. A hollow marker is a point that another
concurrency of the same line beats on both axes.*

| Prefix caching | Concurrency | TTFT ms | Per user tok/s | Total tok/s | Output tok/s | Input tokens from a cache |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| off | 1 | 5,498 | 380 | 11,143 | 86 | 0 % |
| off | 8 | 40,670 | 65 | 12,499 | 113 | 0 % |
| on | 1 | 214 | 362 | 28,110 | 313 | 90.6 % |
| on | 2 | 234 | 251 | 35,247 | 408 | 90.6 % |
| on, host offload | 1 | 204 | 432 | 31,851 | 357 | 90.5 % |
| on, host offload | 4 | 1,223 | 242 | 50,655 | 597 | 90.2 % |
| on, host offload | 8 | 7,946 | 239 | 49,172 | 598 | 89.1 % |
| on, host offload | 32 | 40,390 | 225 | 43,766 | 492 | 84.5 % |

- Without caching, every turn prefills its whole history. The server stays
  near 12,000 total tok/s, and TTFT is 5.5 s even for one session.
- With the prefix cache, one or two sessions get 91 % of their input from
  the cache and TTFT falls to 0.21 s. From 4 sessions on, the sessions need
  more than the 304,128 tokens the device cache held at that server's
  131,072-token context limit, and they evict each other.
- With host offload, evicted KV blocks move to a 600 GB store in host memory
  and come back on the next turn. The frontier moves to 44,000 to 51,000
  total tok/s at 225 to 242 tok/s per user for 4 to 32 sessions.
- A later change to long-context decode (Section 5, KV compaction for one
  request) was measured in a separate 300 s replay with caching on and no
  offload. The single-session speed rose from 379 to 451 tok/s per user.

### Best speed at high interactivity

| Workload, one request | Per user tok/s | TTFT |
| :--- | ---: | ---: |
| JSON output (json-mode-eval), earlier build | 943 | not measured |
| 1k input, sonnet | 826 | 41 ms |
| 32k input, sonnet | 824 | 1.15 s |
| 8k input, sonnet | 726 | 0.25 s |
| Python code instructions, earlier build | 699 | not measured |
| 16k input, sonnet | 647 | 0.53 s |
| MMLU-Pro answers with reasons, earlier build | 641 | not measured |
| Spec-Bench, 13 categories of chat prompts | 488 | not measured |
| Claude Code session, 80k tokens of history, cached, earlier build | 432 to 451 | 0.20 s |
| Translation, summaries, earlier build | 420 to 437 | not measured |
| Creative writing, earlier build | 319 | not measured |

The sonnet and Spec-Bench rows are from the final sweep. The rows marked
"earlier build" are from the builds of Dec 24 (the task prompts at commit
`e3af5ecc`) and weren't measured again.

The spread comes from the drafter's acceptance. A step always costs about
the same time, and it keeps 5.9 tokens on JSON and 2.3 on creative writing
(Section 7).

## 2. Speed over time

![Output tok/s after each step for one request, 64 requests and 96 requests](../assets/hy4_flash/report/trajectory.png)

*Figure 4. Output tok/s at 1k input / 1k output after each step, for one
request, 64 requests and 96 requests. Blue points
run without speculation, where the prompt text doesn't change the speed. The
orange point is the first DFly build on random prompts sampled at
temperature 0.9. Green points are DFly on sonnet prompts, greedy. The Dec 21
row of the table has no point: it was measured on other prompts.*

| Measured (UTC) | Commit | What changed | One request: tok/s, TPOT ms | 64 requests: tok/s | 96 requests: tok/s |
| :--- | :--- | :--- | ---: | ---: | ---: |
| Dec 18 code, measured again on Dec 19 03:11 with a fix for its Engram input | `7fd6ddda` | First port: XLA ops, vLLM TPU's generic sparse-attention kernel, SparseCore gathers | 72, 13.74 | 1,387 | not run |
| Dec 19 02:37 | `4568fafc` | Attention, IndexPool and iHC as Pallas kernels; FP8 dense linears loaded as bf16; small per-layer tensors stacked into one buffer per name | 112, 8.93 | 2,374 | not run |
| Dec 19 13:46 | `12f8b958` | Routing kernel and the dense-expert MoE kernel | 120, 8.27 | 2,653 | not run |
| Dec 19 22:25 | `a88219a5` | Every block as a Pallas kernel; Pallas all-reduces | 126, 7.88 | 2,763 | not run |
| Dec 20 02:43 | `4a5a9ab0` | Engram hash on the device; rows by DMA from pinned host memory | 195, 5.07 | 3,407 | not run |
| Dec 20 08:07 | `ca056d4a` | Expert placement; all-reduce inside the producer kernels; shift-based index math | 220, 4.49 | 3,664 | not run |
| Dec 20 12:23 | `fb3a7a39` | Engram prefill reads on the SparseCores (TTFT -2 to -7 %) | 221, 4.49 | 3,689 | not run |
| Dec 20 20:49 | `939699f0` | DFly drafter with 5 drafts (random prompts, temperature 0.9) | 587, 1.58 | 6,199 | not run |
| Dec 21 11:03 | `04ac55fd` | SparseCore selection and KV compaction, int8 drafter head, vocabulary-parallel verify (latency -2.6 % at 1k to -30 % at 16k, Section 5) | 777, 1.29 on random prompts, greedy | not run | not run |
| Dec 23 19:47 | `2c9d643a` | 7 drafts, adaptive skipping, retrained correction (sonnet prompts from here) | 638, 1.36 | 6,514 | not run |
| Dec 24 19:40 | `32d15cb5` | Greedy tokens from the vocabulary shards; two-stage verify attention; every draft verified above 64 rows | not run | 7,172 | 7,935 |
| Dec 24 21:00 | `95f6eae3` | Split iHC streams | not run | 7,547 | 8,278 |
| Dec 24 21:26 | `4b1e5712` | Sweep of Dec 24 | 581, 1.63 | 7,707 | 8,366 |
| Dec 25 00:43 | `c9146ac9` | Routing before the all-gather | 588, 1.59 | 7,789 | 8,370 |
| Dec 25 05:20 | `2187327d` | One attention call per layer; window keys in 64-key pieces; first Engram read in two parts | 667, 1.37 | 8,121 | 8,654 |
| Dec 25 11:37 | `4d64b231` | The KV write in the attention call for small steps; the gated attention output and its reduce-scatter in one kernel | not run | 7,875 | 8,764 |
| Dec 25 19:06 | `53eed0da` | Less vector work per attention block; eight IndexPool tiles per pass; prefill selection split between chips; Engram rows spread by a kernel | not run | 8,310 | 9,198 |
| Dec 25 23:31 | `5dee8664` | Co-activation expert placement; MoE rows in the latent width | not run | 8,319 | 9,366 |
| Dec 26 18:27 | `b2890a2e` | Selection words keep their layout; final sweep | 715, 1.21 | 8,231 | 9,298 |

The steps fall into five phases:

1. **Make it run (Dec 18).** The first port produced correct text at 72
   output tok/s. Most of its time went to operations the v6e runs badly: FP8
   matmuls and gathers.
2. **One kernel per block (Dec 19).** Each block of the model became one
   Pallas kernel. Output tok/s rose 1.7 to 2.9 times and TTFT fell about 4
   times.
3. **Remove the waits (Dec 20).** The device stopped waiting for the host
   between steps, and collectives moved into the kernels that produce their
   inputs. A single request went from 126 to 220 tok/s.
4. **Speculate, then fill the step (Dec 20 to 24).** The drafter gave 2.7
   times the single-stream speed. The later work raised its acceptance and
   cut the cost of a full 1,024-token step. At 96 requests the output went
   from 6,936 to 8,366 tok/s on Dec 24 alone. The single-request rows fall
   from 638 on Dec 23 to 581 on Dec 24, because the split streams change
   the text of that point's 16 prompts.
5. **Tighten every kernel of the full step (Dec 25 to 26).** Thirteen
   commits merged kernel calls, moved collectives into the kernels around
   them, halved the bytes of the MoE rings and placed the experts by
   co-activation (Section 4). A forward at 96 requests fell from 34.5 to
   30.5 ms, and the output there rose from 8,370 to 9,298 tok/s. Rows of the
   same phase differ by up to 3 % between server starts, and the
   single-request rows also move with the text their 16 prompts produce
   (Section 1).

## 3. The model, the chip, and GPUs

### Hy4-Flash

Hy4-Flash has 220B parameters and uses about 12B of them for one token. The
numbers below are from the model card and the checkpoint's `config.json`.

| Part | Value |
| :--- | :--- |
| Backbone | 42 layers, hidden size 3,072, vocabulary 120,832, 1M-token context |
| Residual path | iHC: 4 residual streams, mixed before and after each block |
| Attention | Gated multi-head latent attention (MLA) with a learnable sink; KV rank 512 + 64 RoPE dims |
| Sliding-window layers | 30 layers, 64 heads, the last 512 tokens |
| Sparse (DSA) layers | 12 layers, 32 heads; for each token, IndexPool selects the 511 best groups of 4 tokens from the whole context, plus the token's own group |
| Feed-forward | Layer 0 dense (13,824 wide); 41 LatentMoE layers: 512 routed experts in a 1,536-dim latent space, top-16 per token, 1 shared expert |
| Engram | 4 layers of hashed bigram and trigram embeddings; each layer has 16 hash heads of 10.3M rows of 96 values; 63.5B parameters |
| Drafter (DFly) | 5 layers, 0.85B parameters; shares the KV cache and IndexPool selection of 5 sparse layers |
| Checkpoint | FP8 (e4m3) weights, 155.5B parameters outside Engram, the vision tower and the drafter |

```mermaid
flowchart TB
  subgraph layer["One decoder layer (42 in total)"]
    direction TB
    s1["4 iHC streams<br/>tokens x 4 x 3072"] --> m1["iHC mix<br/>weighted sum, RMSNorm"]
    m1 --> at["Gated MLA attention<br/>window of 512 or IndexPool groups"]
    at --> m2["iHC mix"]
    m2 --> moe["LatentMoE<br/>top-16 of 512 experts + shared"]
    moe --> s2["4 iHC streams<br/>to the next layer"]
  end
  eng["Engram, 4 layers<br/>n-gram rows from host memory"] -.-> s1
  dfly["DFly drafter, 5 layers<br/>reuses KV and selection"] -.-> at
  style m1 fill:#2e7d32,color:#fff
  style m2 fill:#2e7d32,color:#fff
  style at fill:#1565c0,color:#fff
  style moe fill:#e65100,color:#fff
  style eng fill:#6a1b9a,color:#fff
  style dfly fill:#6a1b9a,color:#fff
```

*Figure 5. One decoder layer. Four Engram layers add n-gram embeddings to the
streams, and the drafter reads the caches of five sparse layers.*

Four properties decide how the model runs on a TPU:

- **Wide and sparse.** A step reads up to 453 MB of expert weights per layer
  and chip, but multiplies few rows with each expert. The step is limited by
  memory bandwidth, and the matrix units stay partly idle.
- **Three kinds of irregular work.** IndexPool picks a top-511 of thousands
  of scores per token, sparse attention reads scattered KV groups, and Engram
  reads hashed rows of 127 GB of tables. These are the candidates for the
  SparseCores.
- **Many small collectives.** Each layer all-reduces twice across the 8
  chips, and the four iHC streams make every row 4 times wider than in a
  plain residual model.
- **A built-in drafter.** The drafter costs no extra KV memory, so
  speculative decoding is the default way to serve the model.

### TPU v6e

One v6e-8 VM (`ct6e-standard-8t`) has 8 chips in a 2x4 mesh, 180 vCPUs and
1,440 GB of host memory. Per chip, from Google Cloud's v6e page:

| Property | TPU v6e (Trillium), per chip |
| :--- | :--- |
| TensorCore | 1, with two 256x256 matrix-multiply units (MXU), a 128x8 vector unit (VPU) and scoped vector memory (VMEM) |
| Peak compute | 918 TFLOPs (bf16), 1,836 TOPs (int8) |
| MXU input formats | bf16 and 8-bit integer; no FP8 |
| HBM | 32 GB (31.25 GiB usable), 1,638 GBps |
| Inter-chip interconnect (ICI) | 800 GBps bidirectional, 4 ports, 2D torus |
| SparseCores | 2; each has 16 vector subcores of 8 lanes and 1 scalar subcore |
| Host link | PCIe Gen5 x8 |

```mermaid
flowchart LR
  subgraph chip["One v6e chip (8 per VM)"]
    direction TB
    tc["TensorCore<br/>2 MXU + VPU, VMEM"]
    sc["2 SparseCores<br/>16 vector + 1 scalar subcore each"]
    hbm["HBM<br/>32 GB, 1,638 GBps"]
    tc <--> hbm
    sc <--> hbm
  end
  host["Host memory<br/>1,440 GB, Engram tables"]
  other["7 other chips<br/>ICI, 800 GBps per chip"]
  host -->|"PCIe DMA, 4 KiB tiles"| tc
  tc <-->|"remote DMA"| other
  style tc fill:#1565c0,color:#fff
  style sc fill:#e65100,color:#fff
  style hbm fill:#2e7d32,color:#fff
  style host fill:#6a1b9a,color:#fff
  style other fill:#263238,color:#eceff1
```

*Figure 6. The parts of a v6e chip that the kernels program. A Pallas kernel
runs on the TensorCore or on the SparseCores and moves data with DMAs
between HBM, VMEM, host memory and other chips.*

The server uses the chips this way:

- **Attention is tensor-parallel (TP8).** Each chip holds an eighth of the
  heads: 4 of a sparse layer's 32 and 8 of a window layer's 64.
- **Experts are expert-parallel (EP8).** Each chip holds 64 of the 512
  experts of every layer. A calibration run places them so that experts
  which fire in the same step sit on different chips.
- **Engram tables stay in host memory,** split by hash head, each chip's
  share on its own NUMA node.
- **The vocabulary is split in 8 shards** for the embedding, the LM head and
  the argmax.

### Comparison with GPUs

Per accelerator, from Google's and NVIDIA's own pages (the appendix quotes
each source):

| | TPU v6e | NVIDIA H100 SXM | NVIDIA B200 |
| :--- | ---: | ---: | ---: |
| Peak bf16 compute | 918 TFLOPs | 1,979 teraFLOPS with sparsity | 2.25 PFLOPS dense (36 PFLOPS with sparsity for 8) |
| FP8 compute | none in the MXU | 3,958 teraFLOPS with sparsity | 4.5 PFLOPS dense (72 PFLOPS with sparsity for 8) |
| Memory | 32 GB | 80 GB | 180 GB (1,440 GB for 8) |
| Memory bandwidth | 1,638 GBps | 3.35 TB/s | 8 TB/s (64 TB/s for 8) |
| Chip-to-chip link | ICI, 800 GBps bidirectional | NVLink, 900 GB/s | NVLink, 1.8 TB/s |
| Second engine for irregular work | 2 SparseCores | none | none |
| 8-accelerator server, on demand | $21.60 per hour | $88.49 per hour | not offered |
| 8-accelerator server, 3-year commitment | $9.76 per hour | $38.86 per hour | $56.71 per hour |

The B200 per-GPU figures are NVIDIA's 8-GPU totals divided by 8, with dense
taken as half the sparse figure as NVIDIA's footnote says. TPU prices are
for us-east1, and GPU prices are for us-central1 (`a3-highgpu-8g` and
`a4-highgpu-8g`).

What the differences mean for this model:

- **Memory.** Eight v6e chips have 250 GiB of usable HBM. The 155.5B
  backbone parameters take 156 GB at one byte each, so they fit, but the
  127 GB of Engram tables (63.5B values in bf16) don't. The tables stay in
  host memory, and the kernels read rows with DMAs (Section 4). vLLM's GPU
  recipe also keeps Engram in host memory by default. The KV cache gets
  what is left: 260,096 tokens.
- **No FP8 matmul.** The checkpoint is FP8, and the v6e MXU doesn't take
  FP8. The dense FP8 linears load as bf16. The routed experts stay FP8 in
  HBM, which halves the bytes a step reads, and the MoE kernel feeds them to
  bf16 matmuls after it copies them into VMEM.
- **Bandwidth per dollar.** The MoE step is bound by memory bandwidth. Eight
  v6e chips read 13.1 TB/s for $9.76 per hour on a 3-year commitment, 1.34
  TB/s per dollar-hour. Eight H100s give 0.69 and eight B200s give 1.13 on
  the same price basis. This is arithmetic from the table, and the two price
  lists are for different regions.
- **Links.** The v6e's 800 GBps is the two-way total of a chip's four
  links, and NVLink's figure is per GPU, so the table's two rows aren't on
  one basis. On this server, collectives took 22 % of a full forward on
  Dec 25 and take 15 % in the final build, plus the reduce-scatter that now
  runs inside the attention output kernel. Much of Section 4 targets them.
- **Software path.** The model card reports that megakernels, 4-bit
  quantization and the drafter push decoding "past 150 tokens/s". It
  doesn't name the hardware, the prompts or the concurrency, so the figure
  isn't a controlled comparison, and no GPU speed was measured for this
  report. The v6e server keeps the FP8 checkpoint and
  measures 647 to 826 tok/s for one request. Section 7 compares the server
  with hosted providers on live traffic.

## 4. Optimizations

Each item gives what changed, why, and what it gained. The gains are
measured on the served model unless the text says microbenchmark.

### Getting the first port to a correct, usable speed

- **FP8 dense linears as bf16.** XLA ran matmuls with FP8 weights at under
  100 GB/s on v6e. In a profile of the first build that produced correct
  text, they took 5.7 of the 15.7 ms of a decode step. The three dense
  linears of each attention layer (`q_b_proj`, `linear_gate` and `o_proj`)
  now load as bf16.
- **Cache layout for the TensorCore.** The shared sparse-attention code
  defaults to a SparseCore gather that needs 16-lane SparseCores. The v6e has
  8 lanes. The model's kernels read and write the caches in a layout the
  TensorCore streams.

### One Pallas kernel per block

The first port ran IndexPool and the iHC mix as XLA ops and moved MoE rows
with gathers. In the Pallas build, each block is one kernel that keeps its
weights in VMEM and writes only its result to HBM:

| Kernel | What it does in one call |
| :--- | :--- |
| `mla_prologue` | The attention projections, norms, RoPE and key absorption up to the attention inputs |
| `hy4_flash_mla_fused-*` | Attention over the paged FP8 KV cache with sinks and window or selection masks; FP8 keys become bf16 with integer ops in VMEM. One call per layer runs the decode rows, the verify windows and the prefill rows |
| `mla_gated_output` | The value up-projection, the sigmoid gate and the output projection |
| `indexpool_*` | IndexPool's pooled-key update and its top-511 selection (a radix select with early exit) |
| `hy4_flash_hc_add_mix` | The iHC mix: add the block output to the streams, compute the gates, reduce the streams, apply the norm |
| `sigmoid_topk_router` | The expert routing: sigmoid, bias, top-16, weights |
| `dense_expert_moe_w8` | The routed experts in FP8, without a sort or a permutation |
| `engram_hash`, `engram_gather` | The n-gram hash on the device and the row reads from host memory |
| `int8_top_tokens`, `vocab_embedding` | The drafter's LM head as an int8 matmul with the argmax in VMEM; the embedding rows by DMA |

Against the first port, output tok/s rose 1.67 to 2.87 times and TTFT fell
3.8 to 5.5 times (appendix).

The MoE kernel carries most of a step, so it got the most work:

- An expert's weights (7.1 MB of FP8) are copied from HBM into VMEM once per
  step. Three buffers let two experts' copies run ahead of the one that
  computes.
- Up to 64 tokens, every token goes through every routed expert, and the
  tokens that don't route there are selected out. Above 64, one-hot matmuls
  move each expert's tokens into tiles of 128 rows and back. No sort runs in
  either case.
- A padding row routes to no expert, so a decode step loads only the experts
  its real tokens use.

### Fewer and fuller kernel calls

Once every block was a kernel, the next gains came from calls that did too
little each. These changes are from Dec 25 and 26. All but the first are
bit-exact.

- **One attention call per layer.** A layer ran up to three attention calls:
  decode rows, verify windows and prefill rows. Each call costs a launch and
  a copy of the page table into scalar memory, about 2 µs even with no
  requests. One call now runs the three as phases. A window layer's verify
  or prefill block also reads its window as one item of 64-key pieces from
  the piece that holds its first key: 640 keys for a verify block of 8
  queries, where two page-aligned blocks of 512 were read before. At 96
  requests the attention kernels took 5.1 to 5.6 ms of a forward instead of
  5.9 to 6.9 ms. The pieces change the order of the softmax sums, so greedy
  outputs differ: ARC-Challenge scored 97.18 (96.93 before) and the first
  2,000 MMLU-Pro questions 76.7 (76.7).
- **The KV write inside the attention call.** In steps of up to 256 tokens,
  the attention call writes the step's keys into the FP8 caches as its
  first phase. A decode iteration of one request fell from 7.54 to 7.36 ms
  (64 prompts, two server starts). At 1,024 tokens the merged call was
  slower (33.87 against 33.78 ms per forward), so larger steps keep the
  separate write.
- **Eight IndexPool tiles per pass.** The pooled-key update built each
  16-group tile with its own two 64-row projections. A 64-row matmul costs
  little less than a 512-row one, so the update now stacks eight tiles into
  one 512-row projection. In a microbenchmark of 96 verify windows it takes
  48 µs instead of 110 µs. In serving at 96 requests, a forward's 12 sparse
  layers spent 329 µs on the update instead of 814 µs (68 µs a layer
  before; 28 µs in the final profile of Section 8).
- **Less vector work per attention block.** The prefill kernel stored each
  row's running softmax maximum and sum over all 128 lanes after every KV
  block, and every reader took lane 0. It built a sparse block's mask with
  four passes over the row's selection words, and it zeroed every masked
  score with a compare and a select. Storing lane 0 only, reading the mask
  from one aligned tile of the words, and dropping the select (a masked
  term is 0 once the row has seen one real key) took a 128-query,
  512-key block at 25k keys from 2.55 to 2.02, then 1.84, then 1.76 µs. In
  serving, the first two took a 1,024-token prefill chunk at 24.5k tokens of
  context from 46.6 to 42.7 ms, and the third cut 0.44 to 0.52 ms from a
  chunk at 32k.
- **Engram rows spread by a kernel.** XLA turned the rows' u32 words into
  bf16 values with relayout copies: 116 µs per decode forward at 96 requests
  and 231 µs per mixed one. A small kernel now builds the rows with one-hot
  matmuls: 21 µs instead of 96 µs for 1,024 tokens of 2 heads.

### Removing the host from the step

A profile of a single-request decode step showed the chips idle for more
than a third of the step. Engram hashed the newest token on the host, so
each step waited for the last step's sampled token to travel to the host
and back.

Now the host stages only where each token's n-gram ids come from. A kernel
hashes the newest token on the device, and another copies the rows from
pinned host memory as 4 KiB tiles. The single-request TPOT fell from 7.9 to
5.1 ms, the 64-request TPOT from 22.7 to 18.4 ms, and TTFT at 8k from 451 to
354 ms.

Stacking the small per-layer tensors (norm weights, gates, sinks, biases)
into one buffer per name cut the compiled forward's inputs from 1,587 to
939. That shortened each launch by 0.2 ms.

### Collectives

Each layer sums two tensors across the 8 chips. Four changes cut that cost:

- **A kernel per size.** Every bf16 all-reduce runs a Pallas kernel that
  moves data chip to chip with remote DMAs. Up to 768 KiB it is a two-shot:
  one round in which every chip sends each other chip one slice
  (reduce-scatter), and one round in which every chip sends its summed
  slice to all others (all-gather). The small MoE output of a decode step
  uses a one-shot, where every chip sends its whole tensor to every other
  chip. Larger tensors go around a ring along the chips' links in both
  directions. In a microbenchmark of a decode step's tensor, the two-shot
  took 9.6 µs and XLA's own all-reduce 13.2 µs.
- **All-reduce inside the producer.** In the model of Dec 20, a two-shot
  all-reduce of a `[16, 3072]` tensor took 10.8 µs: 3.3 for a barrier that
  makes sure every chip's kernel has started, 3.3 for the reduce-scatter
  round, 3.7 for the all-gather round, and the rest to launch. The kernel
  that computes the tensor now signals the barrier at its own start and
  sends the result from VMEM. That saved 2.2 to 3.4 µs on each of the 83
  fused calls of a decode step.
- **Expert placement.** The all-reduce after an MoE layer waits for the chip
  whose experts got the most tokens. A placement of the 512 experts onto the
  8 chips, fitted on routing counts of real text and random tokens, cut that
  wait in a prefill step from 1.74 to 0.74 ms. Throughput rose 1.3 to 3.5 %.
- **Co-activated experts on different chips.** That placement balanced how
  often each chip's experts are used. A small step waits for the chip that
  touches the most experts in that step, and on recorded single-request
  steps the placement was no better there than a random one (11.66 against
  11.72 touched experts on the busiest chip, 7.89 on the mean chip). The
  current placement is fitted on which experts fire in the same step: random
  pair swaps lower the busiest chip's count per step and keep each chip's
  use level. On held-out prompts the busiest chip touches 11.02 experts. At
  96 requests the slowest chip's MoE kernel fell from 331 to 325 µs per
  layer. Output was 9,182 tok/s, against 8,941 and 9,051 for two starts of
  the same code with the old placement; starts differ by up to 3 %, so the
  kernel time is the firmer number.
  The experts' sums run in another order: paired per question,
  ARC-Challenge changed by -0.17 ± 0.24 points and the first 2,000 MMLU-Pro
  questions by 0.00 ± 1.28.

### Splitting the iHC streams across chips

Without the split, every chip mixed the four streams of every token: 34.5 µs
per mix at 1,024 tokens, 2.9 ms of a 37.8 ms forward.

```mermaid
flowchart LR
  subgraph before["Every chip holds every token's streams"]
    direction LR
    b1["attention or MoE<br/>partial sum"] --> b2["all-reduce<br/>all rows to all chips"] --> b3["iHC mix<br/>all rows, 4 streams"]
  end
  subgraph after["Each chip holds the streams of an eighth of the tokens"]
    direction LR
    a1["attention or MoE<br/>partial sum"] --> a2["reduce-scatter<br/>each chip keeps its rows"] --> a3["iHC mix<br/>1/8 of the rows"] --> a4["all-gather<br/>mixed rows, 1 stream"]
  end
  style b3 fill:#e65100,color:#fff
  style a3 fill:#2e7d32,color:#fff
  style b2 fill:#1565c0,color:#fff
  style a2 fill:#1565c0,color:#fff
  style a4 fill:#1565c0,color:#fff
```

*Figure 7. The ring all-reduce already runs as a reduce-scatter phase and an
all-gather phase. The split runs the two phases as separate kernels and puts
the mix between them.*

- In steps of 512 tokens or more, each chip keeps the four streams of its
  own eighth of the tokens. The mix fell from 34.5 to 5.5 µs per call. The
  two collective phases together cost 0.5 ms more per step than the
  all-reduces did, and the small ops around the mix took 0.6 ms less. On
  Dec 24 a full forward fell from 37.8 to 35.2 ms.
- Each MoE layer also routes its own rows before the all-gather, and the
  gather carries the routing (16 expert ids and 16 weights per row) in the
  same ring steps. The routing kernel fell from 0.75 to 0.22 ms per step
  and the router's matmul by 0.15 ms, and the forward fell to 34.5 ms on
  Dec 25.
- With the split alone, output at 64, 96 and 128 requests rose from 7,297,
  7,939 and 8,001 tok/s (a control run of the same build) to 7,547, 8,278
  and 8,454. With the routing change, two server starts gave 8,766 and
  8,675 at 128 requests, and 96 requests stayed at 8,370 and 8,336.
- The sums round in another order, so greedy outputs differ in the last
  bits. Paired per question, ARC-Challenge stayed at 96.93 and the first
  2,000 MMLU-Pro questions changed by +0.95 points (95 % CI ±1.23).

Four later changes (Dec 25 and 26) cut what the split's two ring phases
carry and what runs between them:

- **The attention output and its reduce-scatter in one kernel.** The gated
  output ran as one kernel and its reduce-scatter as the next. One kernel
  now computes the row blocks in the order the ring adds them, two ring
  steps' rows (256) at a time, so each block's matmuls run while the
  previous sums cross the links. In a microbenchmark at 1,024 tokens (wall
  time per call of a loop), a window layer's 8 heads take 81 µs instead of
  99 µs, and a sparse layer's 4 heads 56 µs instead of 70 µs. Section 8
  gives the kernel's device times, alone and in the served model.
  The result is the same to the bit. A forward at 96 requests fell from
  33.44 to 32.87 ms.
- **MoE rows in the experts' latent width.** In split steps of 1,024 tokens
  or more, each chip projects its own rows to the routed experts' 1,536-dim
  latent before the all-gather, and the reduce-scatter after the experts
  carries the latent sums. Both rings move half the bytes. The up projection
  and the shared expert then run on each chip's own rows. For that, every
  chip keeps the shared experts' full weights (1.1 GiB), so the KV cache
  holds 260,096 tokens instead of 302,080 (both with 256 request slots;
  the sweep of Dec 24 ran with 128 slots and 303,104 tokens). Forwards that
  mix decode and prefill rows at 96 requests took 30.5 to 30.9 ms instead
  of 31.4 to 31.9 ms, and a 32k prefill chunk took 1.4 ms less. Forwards of
  1,024 decode tokens got about 0.8 ms longer. Output at 64, 96 and 128
  requests went from 8,264, 9,182 and 9,535 tok/s to 8,319, 9,366 and
  9,509. Paired per question, ARC-Challenge changed by +0.26 ± 0.29 points
  and the first 2,000 MMLU-Pro questions by -0.95 ± 1.23.
  `TPU_HY4_SP_LATENT_MOE=0` keeps the memory for the KV cache.
- **Engram rows by reduce-scatter.** Each chip reads the rows of its 2 hash
  heads for every token, and it needs all 16 heads' rows for its own
  tokens. An XLA all-gather and a relayout copy did that. Each chip now
  puts its rows in its own columns of a zero block, and one reduce-scatter
  leaves every chip its tokens' rows of all heads. Adding zeros is exact.
  The four all-gathers (89 µs per forward) are gone, and the first Engram
  layer's tiles skip a 77 µs relayout.
- **Selection words keep their layout.** The IndexPool's selection words
  passed a conditional as a view with another layout, so every sparse layer
  copied them back for its attention call: 33 µs a layer at 96 requests. A
  Pallas copy inside the conditional keeps the layout the attention kernel
  reads. Mixed forwards took 0.3 to 0.4 ms less, with the same outputs.

### The drafter's and the verifier's token math

- **Int8 LM head for drafts.** Each draft token needs a pass over the chip's
  vocabulary shard (92.8 MB in bf16). The shard is quantized once to int8
  with a scale per row, and the hidden rows are split into two int8 parts.
  The whole int8 shard then fits in VMEM, and a pass falls from 61.5 to
  17.8 µs. Drafts change slightly; the target still verifies them with its
  bf16 head, and acceptance on Spec-Bench stayed at 2.89 to 2.90 tokens per
  step (with 5 drafts).
- **Verification from the vocabulary shards.** The drafts are single tokens,
  so the verifier needs only the draft's probability and one sample from the
  rest. Each chip computes five numbers per row from its shard, and only
  those are gathered. The full logits (`[rows, 120,832]`) no longer cross
  the chips. At 32 requests the sampled verify fell from 0.87 to 0.17 ms a
  step. For greedy requests the same idea raised 96 requests from 6,936 to
  7,563 tok/s.
- **Two-stage verify attention.** A verify window has 8 query rows, too few
  to keep the matrix or vector units busy. The kernel computes one KV
  block's scores while the previous block's softmax update runs. At 96
  requests output rose from 7,563 to 7,767 tok/s.

### Long contexts

- **Verify windows in shared row blocks.** The selection kernel works on
  blocks of query rows. It gave every verify window (6 rows at the time: one
  token and 5 drafts) its own block of 128 rows. Eight windows now share a
  64-row block: 64 windows at 8k fell from 1,847 to 283 µs per sparse layer.
- **Early exit in the radix select.** The top-511 select stops once every
  row's selection is fixed, which real scores reach a few bits below the
  exponent. One window at 32k fell from 59.4 to 33.3 µs.
- **The prefill selection split between chips.** Every chip selected the
  groups of all 1,024 tokens of a prefill chunk, so each row was scored
  eight times. At 25k to 32k tokens of context that took 5.9 to 7.0 ms of
  a 43 to 46 ms chunk. In a split-stream step, each chip now selects only
  the prefill rows of its own two ring blocks, and one ring all-gather
  joins the chips' rows. The selection fell to 2.0 to 2.3 ms and the chunk
  to 38.9 to 41.3 ms. TTFT at 32k fell from 1,294 to 1,213 ms for one
  request and from 2,097 to 1,866 ms for four. The outputs are the same.
- **Prefix caching and host KV offload.** IndexPool's state is per KV page,
  and cache hits end on page boundaries, so the prefix cache needed no new
  state. The host offload moves IndexPool's caches with their KV blocks.
  Section 1 has the results.

The SparseCore parts of the long-context work are in the next section.

## 5. SparseCore

### What a v6e SparseCore is

Each chip has 2 SparseCores next to its TensorCore. Google's documentation
describes them as "dataflow processors that accelerate models using sparse
operations", mainly embedding lookups. Pallas exposes two meshes:

| Mesh | Units per chip | What they do well |
| :--- | :--- | :--- |
| Vector subcores | 32 (16 per SparseCore), 8 lanes of 32 bits each | Histogram scatters, prefix sums, indexed gathers, compaction |
| Scalar subcores | 2 (1 per SparseCore) | Issuing DMAs; the only SparseCore units that can read pinned host memory |

The TensorCore's vector unit works on 1,024 lanes per operation and has the
matrix units. All 32 vector subcores together work on 256 lanes. A
SparseCore kernel can't out-compute the TensorCore on dense work. It can
only do work **while** the TensorCore does something else.

### The costs that set the rules

We measured these with small probes before choosing what to move:

| Property | Measured on v6e | Consequence |
| :--- | :--- | :--- |
| A program that contains any SparseCore call | The TensorCore's first op starts 8 to 14 µs later, even when no step takes the branch with the call | Decide per compiled program, by its token count, whether it may hold a SparseCore call |
| One call, from start to the first SparseCore instruction | 1.7 to 2.6 µs for compact code, 9.2 µs for an unrolled kernel | Keep loops dynamic; the code loads at every call |
| An empty call | 4.7 µs of TensorCore wait | Work below about 5 µs never pays |
| Order | One SparseCore program at a time, in program order | Two calls can't overlap each other |
| Overlap | By default the TensorCore waits for a call right after starting it. One scheduler flag lets other TensorCore work run in between | The serving command sets that flag |
| Indexed gather from HBM | 300 to 620 GB/s | Far below the TensorCore's streaming rate; gather only what is selected |
| Host memory | Only the scalar subcores can copy from host memory, in 4 KiB tiles | The SparseCore can hide host reads, but it can't make them cheaper |

### Use 1: Engram rows from host memory

**Problem.** The four Engram tables are 127 GB and stay in pinned host
memory. Each chip holds 2 of a layer's 16 hash heads. For a 1,024-token
prefill chunk, a chip reads 4 layers x 2 heads x 1,024 tiles of 4 KiB =
33.6 MB over PCIe. When the TensorCore issued those copies, it did nothing
else for 296 µs per Engram layer, 1,186 µs per chunk.

**Kernel.** The two scalar subcores issue the copies. Each takes half of the
(token, head) items and keeps 16 tile copies in flight. The TensorCore later
picks each row out of its tile with a select and a sum. The core of the
kernel (`kernels/hy_v4_flash/engram_gather.py`, shortened) is a ring of DMA
semaphores: copy `j` waits for copy `j - inflight` and reuses its semaphore.

```python
def _sc_gather_kernel(tiles_hbm, *refs, heads, items, per_core, inflight):
    # refs: one host table per hash head, the HBM output, a scalar-memory
    # (SMEM) buffer for the tile indices, and the DMA semaphores.
    tables, out_ref = refs[:heads], refs[heads]
    tiles_smem, sems = refs[heads + 1], refs[heads + 2]
    start = lax.axis_index("core") * per_core  # this subcore's first item
    count = jnp.clip(items - start, 0, per_core)
    pltpu.sync_copy(tiles_hbm.at[pl.ds(start, per_core)], tiles_smem)

    def each(j, act):  # item j: one 4 KiB tile of one head's table
        head = (start + j) % heads
        for h in range(heads):
            @pl.when(head == h)
            def _(h=h):
                col = pl.multiple_of(tiles_smem[j] * 128, 128)
                act(pltpu.make_async_copy(
                    tables[h].at[:, pl.ds(col, 128)],  # pinned host memory
                    out_ref.at[start + j],             # HBM
                    sems.at[j % inflight]))

    @pl.loop(0, count)
    def _(j):
        @pl.when(j >= inflight)
        def _():
            each(j - inflight, lambda copy: copy.wait())
        each(j, lambda copy: copy.start())
```

The kernel runs on `plsc.ScalarSubcoreMesh` with the tables pinned to host
memory, and the model starts it with an `optimization_barrier` on the input
of an earlier layer, so that XLA can't move the call to the step's start.

![Timeline of a prefill chunk with and without the SparseCore copies](../assets/hy4_flash/report/engram_overlap.gif)

*Figure 8. The copies take the same time on either engine. On the scalar
subcores they run during the two decoder layers before the Engram layer.
The numbers are from the build of Dec 20 that first shipped this.*

**Three details decide the gain:**

![TensorCore time on Engram reads for five variants](../assets/hy4_flash/report/engram_wait.png)

*Figure 9. TensorCore time on Engram reads in one 1,024-token prefill chunk,
for each variant we built on Dec 20.*

1. **No cost estimate on the call.** With the scheduler flag, XLA reads a
   call's cost estimate as the time the call takes. With an estimate of the
   bytes at HBM speed (about 10 µs), XLA made the TensorCore wait for the
   call right after the next kernel, long before the copies had ended: 902
   µs of waiting per chunk. Without an estimate, XLA puts the wait where
   the rows are used, and the wait fell to 600 µs.
2. **Start each read two layers ahead.** SparseCore calls run one at a time.
   Four calls issued at the step's start ran back to back, and three of them
   still made the TensorCore wait about 200 µs each. Each read now starts
   two layers before its Engram layer. Two layers took about 1.6 ms at 1,024
   tokens on that build, five times the 296 µs of copies. The first Engram
   layer has only one decoder layer before it ("In the final build" below).
3. **Only for chunks of 256 tokens or more.** A decode step's 64 tokens copy
   in about 20 µs per layer. Moving them would save less than the SparseCore
   costs: 8 to 14 µs at the program's start and about 5 µs for each of the
   four calls. Decode programs hold no SparseCore call and copy with the
   TensorCore.

**Gain.** The prefill chunk fell 3.0 % (33.09 to 32.10 ms), and TTFT fell
2.2 to 6.9 % in all nine benchmark configurations. TPOT didn't change. The
scores of MMLU-Pro, ARC-Challenge and U-MATH stayed in their run-to-run
range, as the same bytes are copied.

### Use 2: a share of the IndexPool selection

**Problem.** A sparse layer scores every visible group of a token's context
and keeps the best 511. The TensorCore finds the 511th score with counting
passes over the row. At 32k tokens, one 1,024-token chunk took 897 µs per
sparse layer.

**Kernel.** A vector subcore selects with a byte histogram: it scatters each
key's byte into 256 buckets, reads the bucket of the 511th key from the
running counts, and stops once every key with the found prefix is kept. All
32 subcores of a chip need about 1.3 times the TensorCore's time for the
same rows, so moving the whole selection would lose.

**Split.** The work is split by blocks of rows. The TensorCore first scores
10/16 of the blocks and writes their sort keys. The SparseCores select those
rows while the TensorCore scores and selects the rest. A merge joins the
mask words. The words are bit-identical to the TensorCore-only path.

| Context | TensorCore only | 10/16 on the SparseCores | Change |
| :--- | ---: | ---: | ---: |
| 8k | 341 µs | 278 µs | -18 % |
| 16k | 526 µs | 374 µs | -29 % |
| 32k | 897 µs | 566 µs | -37 % |

A share of 11/16 makes the SparseCores the slower side. The split runs in
steps of 256 tokens or more. TTFT fell 1.7 to 4.3 % from 8k inputs up.

**A second split, between chips.** Since Dec 25 the chips also divide a
long prefill's rows among themselves (Section 4). In such a step each
chip's TensorCore selects only its own eighth of the prefill rows, and the
SparseCores keep the verify windows' blocks. A chunk at 25k to 32k tokens
of context spends 2.0 to 2.3 ms on selection, where the TensorCore and
SparseCore split alone left 5.9 to 7.0 ms.

### Use 3: KV compaction for sparse-attention verify windows

**Problem.** The sparse attention kernel streams every 512-token KV block
that a query covers and masks the groups IndexPool didn't select. Each query
of a verify window selects at most 2,048 tokens, and the selections of the
window's queries together are about 8 blocks' worth of tokens. They are
scattered over the whole context, so at 32k a window reads 64 blocks to use
8. The call grows with the context: on the build of Dec 21 (5 drafts), 8
windows took 16.6 µs at 1k, 106.6 µs at 8k and about 418 µs at 32k per
layer, and a step runs 17 such layers (12 in the target, 5 in the drafter).
The times in this subsection are from that build.

![Streaming all 64 KV blocks against attending 8 compact blocks](../assets/hy4_flash/report/dsa_compaction.gif)

*Figure 10. KV compaction for the verify window of one request at 32k
tokens of context. The positions of the selected groups are schematic. The
block counts are measured, and the times are for a step of 8 such
requests.*

**Kernel.** For each request, the vector subcores scan the union of the
window's selection bits into a list of groups and copy those groups into
compact pages with the caches' layout. The window's own groups come last and
in order, so every query keeps its causal position. Each query's selection
becomes mask words over the compact groups, and the TensorCore attends over
the compact pages with the same attention kernel. The copy moves 16 groups
per indexed gather, with two gathers in flight, at about 1 TB/s of reads
plus writes.

**Pipelining.** With two runs, the SparseCores copy the second half of the
windows while the TensorCore attends the first half. For 8 windows at 32k,
one run takes 140.4 µs and two runs take 134.0 µs.

**Gate.** A fitted cost model picks, per step and layer, no compaction, one
run or two. Compaction also stays out of the smallest compiled programs,
where it can't pay: a program that contains the call pays the SparseCore's
start cost in every step.

| Verify windows, context | Over the caches | Compacted | Change per layer |
| :--- | ---: | ---: | ---: |
| 1 window, 32k | 56.6 µs | 61.8 µs | +5 µs |
| 4 windows, 32k | 211.3 µs | 106.2 µs | -105 µs |
| 8 windows, 16k | 213.1 µs | 142.8 µs | -70 µs |
| 8 windows, 32k | 417.9 µs | 134.0 µs | -284 µs |
| 32 windows, 8k | 423.9 µs | 343.6 µs | -80 µs |

At first only programs of 32 tokens or more could compact, so one or two
requests (which run the 16-token program) streamed every KV block of their
context. A later change lets the 16-token program compact too, on servers
without the second draft path of Section 6. In a profile of one request
with a 70k-token cached context, the device time of a decode step fell from
9.0 to 7.1 ms. The second draft path and compaction don't work together in
the 16-token program (the outputs were wrong at 16k tokens), so a server
with the second path keeps the limit of 32 tokens and refuses a limit of
16 at load. A server for long contexts gains from running without the
second path, which turns off above 4,096 tokens of context anyway. The
final sweep ran with the second path on, so its rows for one and two
requests at 8k to 32k are without compaction.

### Use 4, optional: a token memory for the drafter

Each request can keep its prompt and output in a device history. A
SparseCore kernel finds the latest earlier occurrence of the request's last
2 to 8 tokens and returns the tokens that followed it, as extra drafts. The
search takes 4 to 8 µs on one vector subcore. It starts while the TensorCore
runs the drafter's layers, and the TensorCore waits 0.1 µs for the result.

The memory helps where the output repeats the prompt: on the build of
Dec 22, HumanEval TPOT fell 24 to 25 % at concurrency 1 against 12 % for
seven drafts alone. On
prompts that don't repeat it costs 1 to 2 %, so the default configuration
leaves it off.

### Benefit margin

![Latency change of each SparseCore switch by input length and concurrency](../assets/hy4_flash/report/sparsecore_ablation.png)

*Figure 11. Each switch turned on alone, on the build it shipped in (5
drafts, random prompts, greedy). The inter-token latency is the time of
one step, because each streamed chunk is one step. At concurrency 1, a
change within ±3 % is inside the noise between server starts
(Section 7). The Engram reads have no row: they were measured on the
earlier build (Figure 9).*

| SparseCore use | Runs when | Gain where it helps | Cost where it doesn't |
| :--- | :--- | :--- | :--- |
| Engram reads | Steps of 256 tokens or more | Prefill chunk -3.0 %; TTFT -2.2 to -6.9 % | None: decode programs don't contain the call |
| Selection share | Steps of 256 tokens or more | Selection -18 to -37 % per layer at 8k to 32k; TTFT -1.7 to -4.3 % | +68 µs per 1,024-token step at 1k context |
| KV compaction | Programs of 32 tokens or more (16 without the second draft path), when the cost model picks it | Latency -11.7 % (8 requests at 16k) and -6.7 % (at 32k); one request at 70k: step 9.0 to 7.1 ms | About 22 µs of start and end per program; +1.1 to +3.2 % at 1k to 16k for one request, which is why the 16-token program first went without it |
| Second compaction run | When the cost model picks it | -4.2 % at 8 requests, 16k | The second call costs about 13 µs |
| Token memory | Off by default | HumanEval TPOT -24 to -25 % | 1 to 2 % on text that doesn't repeat |

End to end on the build that added the selection share and the compaction
(together with the int8 head and the row-block changes of Section 4), the
median inter-token latency fell 2.6 % at 1k, 5.3 % at 8k, 8.1 % at 16k and
11.8 % at 32k for one request, and 15.4 %, 30.0 % and 14.8 % at 8k, 16k and
32k for 8 requests.

### What stayed on the TensorCore

| Candidate | Measured (SparseCore against TensorCore) | Why it stays |
| :--- | :--- | :--- |
| Whole IndexPool selection for decode rows | 3 to 9 % slower end to end at 8k | For 32 decode rows, scoring is 62 of the TensorCore kernel's 75 µs, and a SparseCore call costs what the radix select saves |
| iHC mix (the stream reduction alone) | 70.6 µs on all 32 vector subcores against 56.2 µs as an XLA op, at 1,024 tokens | Dense f32 work with a matmul; a decode call (about 2 µs) is shorter than a SparseCore launch |
| MoE routing | 6.4 µs for 8 rows against 4.2 to 5.5 µs | The window it could hide behind is about 6 µs |
| MoE dispatch and combine | 109.8 µs against 25.8 µs | The MoE kernel has no sort; its one-hot moves hide under the weight copies |
| FP8 dequantization | Not built | The SparseCores would write bf16 copies that the TensorCore reads again |
| Engram reads for decode steps | A single-request step got 18 to 34 µs longer | The start cost exceeds the 26 µs of copies in that step |
| Engram row cache | Saves at most 0.3 % | 22 to 65 % of n-grams repeat, but prefill reads are already hidden |

### Scheduling lessons

- **SparseCore calls collide.** Adding the compaction gate to the sparse
  layers broke the Engram overlap: XLA finishes any SparseCore call in
  flight before a conditional that holds SparseCore calls. Three of four
  Engram reads ended early, and every prefill step lost 0.84 ms. Each read
  was moved to start right after the sparse layer's attention inside its
  window, which cut the loss to 0.13 ms.
- **Decide per program.** A runtime condition isn't enough, because the
  program pays the start cost either way. Each SparseCore use has a minimum
  token count for the programs that may contain it.
- **Keep constants out.** An operand that XLA folds to a constant fails the
  SparseCore lowering. All operands are runtime arrays pinned to HBM, which
  also stops XLA from staging them through VMEM (17 µs per call).
- **Small gathers queue.** XLA offloads its own small gathers to the
  SparseCores, where they wait behind a long custom call. A select and a sum
  on the TensorCore replaced them.

### In the final build

In a full step at 96 requests (Section 8), the Engram reads copy for 1,185
µs on the scalar subcores: about 296 µs for each of the four layers. The
TensorCore waits 112 µs for the first layer's rows and nothing measurable
for the other three, so 91 % of the copy time is hidden. On Dec 20 the wait
was 0.7 µs (Figures 8 and 9).

The first Engram layer sits between decoder layers 0 and 1, and layer 0 has
SparseCore calls of its own, which run one at a time with the read. On
Dec 24 the read started after layer 0's attention, and the TensorCore
waited 156 µs for it. Since Dec 25 the read comes in two halves, one per
hash head of the chip:

- The first half (148 µs) starts when layer 0's selection call has ended.
  It must end before layer 0's verify attention, because XLA finishes a
  SparseCore call in flight before a conditional that holds SparseCore
  calls. The TensorCore waits 106 µs there.
- The second half (149 µs) starts after layer 0's attention output and runs
  behind the mix, an all-gather, layer 0's dense MLP and a reduce-scatter.
  The TensorCore waits 6 µs for it.

The 12 selection calls take 161 µs on the vector subcores, and the
TensorCore waits 0.7 µs for all of them.

## 6. Speculative decoding: changes to the algorithm

### The drafter as the checkpoint ships it

The checkpoint's DFly drafter is five decoder layers that share the target's
embedding and LM head. One step works like this:

```mermaid
flowchart LR
  t["Target forward<br/>verifies last token + drafts"] --> rs["Rejection sampler<br/>keeps drafts before the first miss, +1 token"]
  rs --> d["Drafter forward<br/>1 block per request"]
  d --> h["LM head, slot by slot<br/>next drafts"]
  h --> t
  style t fill:#1565c0,color:#fff
  style rs fill:#2e7d32,color:#fff
  style d fill:#e65100,color:#fff
  style h fill:#6a1b9a,color:#fff
```

*Figure 12. One speculative step. Both forwards are compiled programs on the
8 chips, and the next step's target forward starts before the host has seen
this step's result.*

- **Verify.** The target runs one forward over each request's last sampled
  token and its five drafts. The rejection sampler keeps the drafts before
  the first one it rejects, plus one token of the target's own. A step
  therefore yields 1 to 6 tokens.
- **Draft.** The drafter runs one forward over a six-token block per
  request: the sampled token, fused with the target's final hidden state,
  then five mask tokens. Draft layer `i` keeps no cache of its own. It
  writes its block into the KV cache of one of the target's sparse layers
  (25, 29, 33, 37 and 41) and attends to the groups that the target's
  IndexPool selected for the last accepted token.
- **Read.** Draft `k` is the greedy token of the LM head at slot `k + 1`,
  after a small network (the hidden correction, 47M parameters) corrects the
  slot's state with the embedding of the token before it.

Drafts are greedy for every request. Under sampling, the rejection sampler
accepts a draft with the target's probability for it, so outputs still
follow the target's distribution.

Against plain decoding, this drafter gave 1.5 to 1.9 times the output on
natural prompts (Spec-Bench) and up to 2.7 times for one request.

### Why change the algorithm

Two measurements set the direction:

- **Acceptance falls with the draft's position.** On code, the five drafts
  were accepted in 85, 69, 56, 46 and 37 % of the steps. On news summaries:
  67, 42, 28, 18 and 11 %. The later drafts are verified in every step and
  are mostly thrown away.
- **Verifying a draft costs time.** In profiles of the first DFly build, a
  verify forward over six tokens takes 5.65 ms for one request, against
  4.84 ms for a plain decode forward. Most of the difference is the MoE
  loading more experts. About 50 µs of it belongs to each draft, and the
  rest to the window as a whole.

A longer window helps only where its extra drafts are accepted, and it hurts
everywhere else. So the changes add drafts, learn which drafts are worth
verifying, and make the drafts better.

![One speculative step with skipping and a second path](../assets/hy4_flash/report/dfly_step.gif)

*Figure 13. One step of one request with the changes below. The tokens, the
survival values and the threshold are examples. A real single request has a
lower threshold (about 0.015 on prose).*

### Longer windows

`num_speculative_tokens` can be up to 13. The drafter appends more mask
slots to its block and reads drafts from them. A window of `K` drafts can
restart up to `K` tokens back, so IndexPool's ring of recent keys per page
grew from 8 to 16 rows. The final configuration uses 7 drafts.

From about 100 concurrent requests the best window is shorter. The server
batches 1,024 tokens a step, and a request with `K` drafts takes `1 + K` of
them. With fewer drafts more requests fit in a step and the prefill of
arriving requests gets more of it, so requests wait less for their first
token and each runs slower. Measured on Dec 25 and 26 on sonnet 1k / 1k, one
server start per draft count (the 7- and 5-draft rows at commit `5dee8664`,
the 6-draft rows at `170c3bff`):

| Drafts | Concurrency | TTFT ms | Per user tok/s | Output tok/s | Tokens a step |
| :--- | ---: | ---: | ---: | ---: | ---: |
| 7, retrained correction | 64 | 190 | 167 | 8,319 | 4.72 |
| 7, retrained correction | 96 | 1,540 | 138 | 9,366 | 4.70 |
| 7, retrained correction | 128 | 4,719 | 138 | 9,509 | 4.67 |
| 6, retrained correction | 64 | 170 | 156 | 8,140 | 4.44 |
| 6, retrained correction | 96 | 751 | 131 | 9,605 | 4.50 |
| 6, retrained correction | 128 | 3,679 | 130 | 9,987 | 4.50 |
| 5, checkpoint's correction | 64 | 168 | 147 | 7,739 | 4.14 |
| 5, checkpoint's correction | 96 | 423 | 119 | 9,400 | 4.21 |
| 5, checkpoint's correction | 128 | 2,615 | 117 | 10,060 | 4.21 |

Seven drafts are best up to 64 requests. Six make the most output at 96
requests, and five at 128 (10,060 tok/s, with 104 requests running at a
time against 87 for seven drafts). A second start of six drafts gave 9,612
and 9,965 tok/s at 96 and 128 requests. Switching the count by load on one
server didn't pay. vLLM's batch-size schedule gives the 1,024-token program
one window length, and a schedule of 7 drafts up to 64 requests and 5 above
gave 7,178, 8,705 and 9,622 tok/s at 64, 96 and 128 requests, below the
best fixed count at each point.

### An acceptance estimate learned while serving

The drafter learns how often its drafts are right, without training:

- One table, shared by all requests, holds two counts (accepted, trials) for
  each draft position and each of 16 buckets of the drafter's probability
  `p` for its draft (bucket `floor(16 p)`).
- After each verify, every request adds its outcomes inside the drafter's
  program. Each draft up to the first rejected one is a trial, and each
  draft before it is an accepted trial.
- A cell that gains trials first decays toward its prior:
  `counts = 0.995 * counts + 0.005 * prior`. A cell nobody has used starts
  at its bucket's midpoint with the weight of 4 trials.
- A draft's rate `r` is accepted / trials of its cell. Its survival is
  `s_k = r_1 * r_2 * ... * r_k`: the estimated chance that draft `k` and all
  drafts before it are accepted.

### Draft skipping

A draft whose survival is below a threshold becomes a skipped token:

- Every request still has a window of the same length, so no program
  recompiles when the number of live drafts changes.
- The MoE routes a skipped token to no expert, and the MoE kernel copies
  only the experts that live tokens use. A skipped draft saves about 50 µs
  of a step, most of what verifying it costs.
- The rejection sampler counts a skipped token as rejected, so skipping
  can't change the output.

### A threshold that follows the step's load

A draft stays when its expected gain is more than the tokens its verify time
would give at the step's own rate:

```text
keep draft k  if  s_k >= 50 µs * T / (5,800 µs + 800 µs * B)

B = requests in the step
T = expected tokens of the step = sum over requests of (1 + s_1 + ... + s_K)
```

The three constants were measured on this server on Dec 22: 50 µs per
verified draft, 5,800 µs for a step and 800 µs more per request. The
threshold is about 0.015 for one request that writes prose. It rises with
the number of requests and with their acceptance, to about 0.17 for eight
requests that write code and keep 5.1 tokens a step each
(50 x 41 / 12,200). With seven drafts it can't pass 0.26. A step with more
than 64 verify rows keeps every draft: the
MoE kernel then gathers each expert's tokens into tiles, and one more draft
adds almost no MoE work. That rule raised output by 2.7 to 4 % at 16 to 96
requests.

### A retrained hidden correction

The checkpoint's drafter was trained for five drafts. A 7-draft window reads
two slots it never trained on. We retrained only the hidden correction (47M
parameters) on the drafter's own slot states:

1. Serve the 7-draft configuration with a dump switch, and send it 15,369
   prompts that no measurement uses. In 40 minutes that gave 2.3M rows of
   slot states and the tokens the target accepted.
2. Train one epoch on one chip.
3. Serve with the new tensors in place of the checkpoint's.

On held-out requests, the accepted drafts per step rose from 1.65 to 1.86. A
fifth of the data gave less than half of that gain. Served on 13 prompt
sets outside the training data, tokens per step changed by -0.7 to +8.1 %
and the single-request TPOT by -6.7 to +1.0 %. The drafter's layers, the
embedding and the LM head are unchanged.

### A second draft path for a single request

With one request, a 16-token program has 8 unused rows. The step uses them
to verify a second path:

- **Where to branch.** The path leaves the chain at the depth `j` with the
  highest `p_1 * ... * p_(j-1) * q_j`. Here `p_i` is the drafter's
  probability for its draft at depth `i`, and `q_j` is the probability of
  its runner-up at depth `j`. This is the chance that the chain is right up
  to `j` and the runner-up takes over there.
- **What it holds.** The runner-up and the drafter's greedy continuation of
  it, drafted as one extra row in the drafter's passes. Branch drafts with
  survival below 0.05 are skipped.
- **How it is verified.** The target verifies the path as a second request
  in rows 8 to 15 of the same program. The path needs its own copy of the
  request's newest KV page, so its block table points at a scratch page that
  a kernel fills inside the forward. When the path accepts more tokens, its
  rows replace the chain's, and the next forward copies the page back.
- **Exactness.** Both paths are scored against the target's greedy tokens,
  so the output is the single path's.

On the build of Dec 23, for one request, the path added 5.0 to 12.4 %
tokens per step on the short prompt sets it was measured on, and TPOT
changed by -5.8 to +0.5 % (HumanEval is the one set that got slower). A
step with the path cost 0.5 to 0.6 ms more at short contexts: about 270 µs
of MoE for the branch tokens, 160 µs of window attention for the second
request, 127 µs in the drafter, and the rest in collectives and copies.
The cost grows with the context (1.03 ms at 32k), so the path turns off
above 4,096 tokens of context. With eight requests it raised TPOT by 1.2
to 2.4 %, so it is a single-stream setting.

### What the changes gained

![Acceptance by draft position for five tasks](../assets/hy4_flash/report/acceptance_by_position.png)

*Figure 14. Share of steps that accept the draft at each position, for one
request. Orange is the checkpoint's DFly with 5 drafts, and blue is the
final drafter configuration with 7, both at commit `e3af5ecc`.*

![Median TPOT per task for one request, start and final](../assets/hy4_flash/report/tasks_tpot_c1.png)

*Figure 15. Median TPOT of one request per task at commit `e3af5ecc`. No
tuning or training used the Python code, XSum, WMT16 and MMLU-Pro prompts.*

| Change | Measured alone | Output changes |
| :--- | :--- | :--- |
| 7 drafts with adaptive skipping | TPOT -12 to +1 % for one request and -11 to -1 % for eight, against 5 drafts; never slower beyond run noise | None (greedy outputs equal on every prompt) |
| Retrained correction | Tokens per step -0.7 to +8.1 %; TPOT -6.7 to +1.0 % for one request | None |
| Second path | Tokens per step +5.0 to +12.4 %; TPOT -5.8 to +0.5 % for one request | None (1,127 of 1,127 held-out outputs equal) |
| All of them, against the checkpoint's DFly | Tokens per step +15 to +31 %; TPOT -3.7 to -16.3 % for one request, -1.5 to -12.4 % for eight | None (280 of 280) |

Tokens per step rose by about the same factor in each quarter of a request
(on code, paired per request: 1.30, 1.34, 1.33 and 1.30 times), so the gain
doesn't depend on how far the request has run.

### How the changes were judged

- **Held-out prompts.** Each change was scored on prompt sets that no tuning
  or training had used, against a server that differed only in the setting
  under test.
- **Paired per request.** TPOT changes are per-request ratios with a
  bootstrap 95 % interval. A single-run difference under about 3 % isn't
  claimed.
- **A rule fixed before the run.** Each final comparison had its pass rule
  written before the server started. Seven earlier commits that had been
  tuned on their own test prompts were reverted when held-out runs showed no
  gain.
- **Exact outputs.** Greedy outputs for one request must equal the reference
  server's, and the reference itself is checked against a server without
  speculation.

The appendix lists the methods that were measured and not used.

## 7. Results and evaluation

### Method

- **Hardware.** One `ct6e-standard-8t` VM: 8 v6e chips, TP8 for attention,
  EP8 for experts, FP8 KV cache.
- **Server.** `vllm serve` with 1,024 batched tokens per step. The final
  configuration is 7 drafts, adaptive skipping, the retrained correction,
  the second path up to 4,096 tokens of context, greedy tokens from the
  vocabulary shards, split iHC streams with MoE rows in the latent width,
  and the co-activation expert placement.
- **Load.** `vllm bench serve` with 4 requests per concurrency slot (at
  least 16), 1,024 output tokens with `--ignore-eos`, greedy. The sonnet
  prompts are slices of vLLM's `sonnet.txt`. Every request of the final
  sweep completed.
- **Metrics.** TTFT and TPOT are per-request medians. Per-user speed is
  1,000 / median TPOT. Output tok/s counts all requests over the run.
- **Noise.** Two starts of the same build differ by up to 3 % in output
  tok/s, for one request and at high concurrency alike.

### Throughput by build

Output tok/s at 1k input / 1k output:

| Concurrency | First port | Pallas kernels | Kernels of Dec 24, no speculation | Final, with DFly | Final against first port |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 72 | 126 | 218 | 715 | 9.9x |
| 8 | 442 | 736 | 1,116 | 2,512 | 5.7x |
| 32 | 1,019 | 1,870 | 2,524 | 5,260 | 5.2x |
| 64 | 1,387 | 2,763 | 3,608 | 8,231 | 5.9x |
| 128 | not run | not run | 4,894 | 9,600 | |
| 256 | not run | not run | 4,960 | 9,843 | |

- The kernels alone give 2.5 to 3.0 times the first port (the column
  without speculation). That column is a sonnet run of Dec 24 at commit
  `6f801f04`, and it wasn't repeated with the kernels of Dec 25 and 26; the
  Dec 20 run on random prompts gave 221 and 3,689 tok/s at 1 and 64
  requests. The Pallas column's one-request cell is from a second run of
  that build (the appendix table has the first run's 124 tok/s).
- The drafter and the later kernel work give another 2.0 to 3.3 times, with
  4.6 to 5.3 tokens per step on this text.
- The run without speculation used 2,048-token steps
  (`--max-num-batched-tokens 2048`), and each request is one row of a step.
  It kept gaining up to 128 requests, and then its KV cache was full: 153
  requests of up to 2,048 tokens ran at a time (without the drafter's
  programs, that server's cache held 315,392 tokens). With DFly the limit
  is the 1,024-token step (80 to 87 running requests of 8 rows).

### Accuracy

All evaluations use `reasoning_effort=no_think`: MMLU-Pro with 12,032
questions and a 5-shot chain-of-thought prompt, ARC-Challenge with 1,172
questions, and U-MATH with 900 text problems judged by the served model.

| Build | MMLU-Pro, micro / macro | ARC-Challenge | U-MATH |
| :--- | ---: | ---: | ---: |
| First port | 82.9 / 82.4 | 96.8 | 80.3 |
| Pallas kernels (`a88219a5`) | 83.4 / 82.9 | 96.9 | 81.7 |
| With the DFly drafter (`939699f0`) | 83.1 / 82.7 | 96.8 | 80.3 |
| With the SparseCore work (`04ac55fd`) | 83.1 / 82.6 | 96.8 | 80.6 |
| DFly configuration of Dec 24 (`e3af5ecc`) | not run | 96.8 | not run |
| Split iHC streams (`95f6eae3`), on against off | +0.95 ± 1.23 points, paired, on the first 2,000 questions | 96.93 against 96.93 | not run |
| Window keys in 64-key pieces (`2187327d`), after against before | 76.7 against 76.7 on the first 2,000 questions | 97.18 against 96.93 | not run |
| Co-activation expert placement (`0b209ffa`), new against old | 0.00 ± 1.28 points, paired, on the first 2,000 questions | 96.76 against 96.93 (-0.17 ± 0.24, paired) | not run |
| MoE rows in the latent width (`5dee8664`), on against off | -0.95 ± 1.23 points, paired, on the first 2,000 questions | 97.01 (+0.26 ± 0.29, paired) | not run |
| Model card, Base model | 71.1 | 95.0 | 69.8 |

The model card reports these benchmarks for the Base model, so the instruct
checkpoint scoring higher is expected. A broken port scores far below. Every
build also passes a 13-prompt smoke test that includes recalling a
passphrase from 8k tokens back.

### Speed by task

Figure 15 gives the single-request TPOT and speed for seven tasks, measured
at commit `e3af5ecc`. Tokens per step decide it: JSON keeps 5.9 and reaches
943 tok/s per user, and creative writing (no_robots Generation) keeps 2.3
and reaches 319. For eight requests that configuration is 1.5 to 12.4 %
faster than the checkpoint's DFly on the four held-out tasks.

Natural chat prompts keep fewer tokens than the sonnet text:

| Prompts | Concurrency | Per user tok/s | Output tok/s | Tokens per step |
| :--- | ---: | ---: | ---: | ---: |
| Spec-Bench, 13 categories, up to 512 tokens | 1 | 488 | 462 | 3.29 |
| Spec-Bench | 32 | 137 | 3,932 | 2.95 |
| Math reasoning with thinking on, up to 4,096 tokens | 1 | 601 | 554 | 4.07 |
| Math reasoning with thinking on | 8 | 282 | 1,528 | 3.61 |

The answers of the thinking run have very different lengths, and the last
long answer runs alone. Its output tok/s at 8 requests (1,528, and 1,922 on
Dec 24 at 281 tok/s per user) depends on that tail.

### Against hosted providers

OpenRouter publishes each provider's median throughput over its last 30
minutes of traffic. These rows were read at 02:39 UTC on 2026-12-24:

| Provider | Median tok/s | Input / output price per million |
| :--- | ---: | ---: |
| DeepInfra | 204 | $0.07 / $0.281 |
| Fireworks | 96.5 | $0.07 / $0.281 |
| Featherless | 93 | $0.039 / $0.1435 |
| Fireworks Spot | 90 | $0.035 / $0.1405 |
| Pearl Research | 67 | $0.04 / $0.16 |
| Tencent | 49 | $0.07 / $0.281 |

The v6e server's per-user speed is above every provider's median up to 32
concurrent requests (209 tok/s), and above all but DeepInfra's at every
concurrency up to 256 (137 tok/s). The two sides aren't measured the same
way: the providers' numbers are live traffic with each user's prompts and
sampling, measured by OpenRouter, and ours are one benchmark measured on the
VM.

### Limits of these results

- All sweeps are greedy. The model's default temperature is 0.9, and
  sampling lowers the drafter's acceptance: on Spec-Bench at 32 requests
  with 5 drafts, 2.67 tokens per step against 2.89 for greedy.
- The split iHC streams change greedy outputs in their last bits
  (Section 4). The 280 of 280 equal outputs are for the changes to the
  drafter, measured without the split.
- Sonnet text with `--ignore-eos` keeps 3.6 to 6.2 tokens per step, more
  than natural chat (about 3).
- The numbers come from one VM and mostly one server start per point.
- Prefix caching shares whole 1,024-token KV pages, so a cache hit
  recomputes up to 1,023 tokens.
- The 30 window layers keep the whole context in the KV cache although they
  read only its last 512 tokens. That is why the cache holds only 260,096
  tokens.

## 8. Profile analysis

### How the profiles are made

The server's phased profiler captures 8 steps of each kind (decode only,
prefill heavy, balanced) on every chip. The captures are xplane files. We
read them with `xprof`'s trace-viewer conversion, which gives one event per
device operation with its start and duration: the TensorCore's ops, each
SparseCore's ops, and the compiled programs around them. The scripts in
`scripts/hy4_flash/report/` turn those events into the two figures below.

### A full step at 96 requests

![Device time of one forward by kernel family for four builds](../assets/hy4_flash/report/step_breakdown_c96.png)

*Figure 16. Device time of one target forward (1,024 tokens, 96 requests) on
one chip (rank 0), by kernel family. Median of the 7 full steps of each
capture. The table below is the last bar. In the last bar the attention
projections include the reduce-scatter of the gated output, which the other
bars count as a collective.*

| Kernel family | ms per forward | Share | Where it stands |
| :--- | ---: | ---: | :--- |
| MoE experts | 12.5 | 41 % | 305 µs per layer. Reading 453 MB of expert weights at 1,638 GBps takes 277 µs, so the kernel runs at 91 % of the memory bound |
| Attention projections | 5.0 | 16 % | The gated output with its reduce-scatter takes 80 µs in a window layer and 66 µs in a sparse layer, 3.2 ms a forward. The prologue takes 31 µs a layer and the KV write 13 µs |
| Collectives | 4.5 | 15 % | Per layer, 35 µs for the all-gather before attention, 22 µs for the all-gather of latent rows before the experts and 43 µs for the reduce-scatter after them, which waits for the slowest chip. Was 7.6 ms |
| Window attention | 3.2 | 10 % | 105 µs per layer for the verify windows and the prefill rows in one call. Was 4.4 ms in two calls |
| Sparse attention and IndexPool | 2.6 | 9 % | Per sparse layer, 132 µs for the verify windows and 28 µs for the IndexPool update (68 µs before) |
| Router and dense MLPs | 1.3 | 4 % | Was 2.6 before routing moved ahead of the all-gather and 1.8 after it. The projection to the latent width now runs on each chip's own rows |
| iHC mix | 0.5 | 2 % | Was 2.9 before the streams were split |
| Everything else | 0.9 | 3 % | Includes 0.11 ms of waiting for the first Engram rows and 0.09 ms where the TensorCore runs nothing |

The forward took 34.46 ms in the profile of Dec 25 (the third bar) and takes
30.53 ms now, so the changes of Dec 25 and 26 cut it by 3.9 ms, 11 %. The
drafter's program adds 2.12 ms per step. Its largest parts are 0.68 ms of
sparse attention and 0.69 ms of collectives.

The chip is busy for 99.7 % of the forward. What is left to gain is inside
the kernels and between the chips:

- **MoE load across chips.** Per layer, the slowest chip's MoE kernel runs
  22 µs longer than the average (330 against 308 µs), and the
  reduce-scatter that follows waits for it. Over 41 layers that is about
  0.9 ms of a step. It was 28 µs on Dec 25, before the co-activation
  placement. What remains differs from step to step.
- **Weight prefetches during the gated output.** In the model the gated
  output with its reduce-scatter takes 80 µs of device time for a window
  layer's 8 heads. In a microbenchmark of a chain of 8 layers it takes 57
  µs of device time, and 75 µs once XLA copies the next kernel's weights
  into VMEM while it runs. Reading those weights without the prefetch was
  slower overall (appendix D).
- **Verify attention.** The 80 to 87 windows of 8 rows are many small
  matmuls. The
  two-stage kernel overlaps them, and the rest is per-block overhead.
- **MoE weights.** The kernel is at the memory bound. Only fewer bytes would
  help, and the v6e has no 4-bit matmul.

### What the device does, microsecond by microsecond

![Device trace of one forward: whole run and first 1.5 ms](../assets/hy4_flash/report/device_trace_c96.png)

*Figure 17. One forward as the device ran it (the step of median length).
Top: all 30.5 ms colored by kernel family, where the 41 blue blocks are the
MoE layers. Bottom: the first 1.5 ms on the TensorCore and on the
SparseCores.*

Reading the bottom panel from the left:

1. **Embedding and its all-reduce** (27 and 128 µs). The token rows come
   from the chips' vocabulary shards.
2. **Layer 0, a sparse layer.** An all-gather brings the mixed rows (34 µs).
   The prologue (26 µs), the IndexPool update (28 µs) and the selection
   follow.
3. **The selection split.** The TensorCore writes the sort keys of 10/16 of
   the row blocks. Both SparseCores select them in 9 µs
   (the two amber marks at 316 µs) while the TensorCore selects the rest
   and writes the step's keys into the KV cache. The TensorCore doesn't
   wait.
4. **The first half of the Engram read.** The first Engram layer sits
   between decoder layers 0 and 1. The rows of the chip's first hash head
   copy for 148 µs from 420 µs, when the selection call has ended. The
   TensorCore runs the attention's decode and prefill rows (34 µs) and then
   waits 106 µs (hatched): the copy must end before the verify attention.
5. **Sparse attention** over the verify windows (132 µs), then the gated
   output with its reduce-scatter in one kernel (68 µs).
6. **The second half of the Engram read** copies for 149 µs from 769 µs.
   In that time the TensorCore runs the mix, an all-gather, layer 0's dense
   MLP and a reduce-scatter, and then it waits 6 µs. The other three Engram
   layers have two whole decoder layers before them, and their reads are
   fully hidden.
7. **Layer 1** repeats the pattern, with its selection call on the
   SparseCores at 1,083 µs. Its MoE layer follows: the router at 1,365 µs
   (7 µs), the all-gather of latent rows (22 µs) and the experts from
   1,400 µs (332 µs).

### One request

In a profile of the final build, a decode step of one request at 1k tokens
of context takes 7.09 ms for the target and 0.76 ms for the drafter. The
step has seven drafts and the second path, so the target verifies two
windows of 8 rows:

| Part of the target forward | ms | Note |
| :--- | ---: | :--- |
| MoE experts | 2.39 | 41 layers of 58 µs on average: each copies the experts that the rows of both windows route to |
| MoE up-projection, shared expert and all-reduce in one kernel | 1.14 | 28 µs per layer on average |
| Attention output and all-reduce in one kernel | 0.61 | 14.6 µs per layer on average |
| Attention prologue | 0.27 | 6.4 µs per layer on average |
| Window and sparse attention with the KV write, IndexPool | 0.72 | One attention call per layer: 15 µs in a window layer, 11 µs in a sparse layer; the IndexPool kernels take 11 µs per sparse layer |
| Router and dense matmuls | 0.59 | |
| iHC mix | 0.17 | 2.0 µs per call |
| Waits for weight copies, other, idle | 1.20 | 0.89 ms where the TensorCore runs nothing |

The benchmark's mean step is shorter than the profiled one: 7.2 ms (5.30
tokens per step at a mean TPOT of 1.36 ms) against 7.85 ms. So part of the
0.89 ms of idle time is the profiler's own cost. For one request the step
is bound by weight reads too: each live row routes to 16 experts, and the
MoE kernel copies every routed expert's 7.1 MB once per layer.

## 9. Profit analysis

### Assumptions

- **Revenue.** Every measured token is sold at OpenRouter's price for
  `tencent/hy4-flash`. The list price is $0.07 per million input tokens and
  $0.281 per million output tokens (DeepInfra, Fireworks and Tencent). The
  lowest price is $0.035 and $0.1405 (Fireworks Spot).
- **Cost.** Only the TPU VM, at Google Cloud's list price for v6e in
  us-east1: 8 chips at $2.70 on demand, $1.89 on a 1-year commitment, $1.35
  with DWS Flex-start, $1.22 on a 3-year commitment, and $0.573957 on Spot.
- **Load.** The sonnet 1k / 1k sweep: one input token per output token, so
  an output token earns $0.351 per million with its input. The server runs
  full for the whole hour.
- **Service level.** Each user gets more than 110 tok/s.
- **Rounding.** Revenue is computed from the unrounded token rates and the
  unrounded Spot price ($4.5917 per hour), so a cell can differ by a cent,
  or a break-even rate by 2 tok/s, from what the rounded columns give.

### When the server earns more than it costs

![Revenue per server-hour against server cost by price basis](../assets/hy4_flash/report/profit.png)

*Figure 18. Revenue per server-hour at each concurrency, against the server's
hourly cost on each price basis.*

| Concurrency | Per user tok/s | Output tok/s | Revenue per hour, list | Margin, Spot | Margin, 3-year | Margin, Flex-start | Margin, 1-year | Margin, on demand |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 16 | 261 | 3,549 | $4.49 | -$0.11 | -$5.27 | -$6.31 | -$10.63 | -$17.11 |
| 32 | 209 | 5,260 | $6.65 | +$2.06 | -$3.11 | -$4.15 | -$8.47 | -$14.95 |
| 64 | 156 | 8,231 | $10.40 | +$5.81 | +$0.64 | -$0.40 | -$4.72 | -$11.20 |
| 96 | 138 | 9,298 | $11.75 | +$7.16 | +$1.99 | +$0.95 | -$3.37 | -$9.85 |
| 128 | 138 | 9,600 | $12.13 | +$7.54 | +$2.37 | +$1.33 | -$2.99 | -$9.47 |
| 192 | 138 | 9,750 | $12.32 | +$7.73 | +$2.56 | +$1.52 | -$2.80 | -$9.28 |
| 256 | 137 | 9,843 | $12.44 | +$7.85 | +$2.68 | +$1.64 | -$2.68 | -$9.16 |

The answer by price basis, at the list token price:

| Server price basis | Cost per hour | Output tok/s to break even | Profitable from |
| :--- | ---: | ---: | :--- |
| Spot | $4.59 | 3,634 | 32 requests (+$2.06 per hour), at 209 tok/s per user |
| 3-year commitment | $9.76 | 7,724 | 64 requests (+$0.64), at 156 tok/s per user and a 0.17 s TTFT |
| DWS Flex-start | $10.80 | 8,547 | 96 requests (+$0.95), with a 1.5 s TTFT |
| 1-year commitment | $15.12 | 11,966 | Never: list prices would have to rise 1.22 times |
| On demand | $21.60 | 17,094 | Never: list prices would have to rise 1.74 times |

- **The 3-year case.** At 96 requests the margin is 20 % of the cost. The
  server must be full 83 % of the time to break even, and 78 % at 256
  requests. On Dec 24 the same point had a margin of $0.81, 8 % of the cost.
- **Fewer drafts earn more at the top.** With five drafts, 128 requests
  reach 10,060 tok/s (Section 6): $12.71 of revenue and +$2.95 per hour on
  the 3-year price, at 117 tok/s per user. Six drafts give $12.62 and
  +$2.86 at 130 tok/s per user.
- **Speculation decides it.** Without the drafter, the server of Dec 24
  earned at most $6.27 per hour, below every price basis except Spot.
- **Per token.** At 96 requests the server makes 66.9 million tokens an hour
  (input and output). On the 3-year price that costs $0.146 per million,
  against $0.1755 of blended revenue.
- **At the lowest provider price,** revenue peaks at $6.22 per hour. Only
  Spot covers that, from 64 requests.
- **Each percent of throughput is worth $0.12 per hour** at the peak.

### Where it doesn't pay

- **Agentic traffic.** Coding agents resend their history. Providers bill
  cached input at $0.003 per million, 4 % of the new-input price. With the
  prefix cache and host offload, the session replay of Dec 24 earned $2.40
  per server-hour at 8 sessions, because 89 % of its input bills at the
  cached price. Its most was $2.58 at 32 sessions, where each turn waited
  40 s for its first token. It would need 1.78 times the list price to
  cover Spot.
- **Long inputs.** At 8k input per 1k output, with 7 of every 9 input
  tokens billed at the cached price (the share of an agentic mix), the best
  point earns $4.10 per hour.
- **Natural chat.** The drafter keeps about 3 tokens per step on chat
  prompts, against 4.6 on sonnet text. Spec-Bench at 32 requests gives 3,932
  output tok/s where the sonnet sweep gives 5,260. A chat workload reaches
  the break-even output rate later than this sweep, or not at all on a
  3-year price.
- **Idle hours and other costs.** Disks, network egress and operations
  aren't counted.

## Appendix

### A. Full concurrency sweep

Final configuration at commit `b2890a2e`, one server start on 2026-12-26,
sonnet prompts, greedy, 1,024 output tokens, `--max-num-seqs 256`. All
requests completed.

| Input / output | Concurrency | TTFT ms | TPOT ms | Per user tok/s | Total tok/s | Output tok/s | Output tok/s per chip | Tokens a step |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| sonnet 1k / 1k | 1 | 41 | 1.21 | 826 | 1,430 | 715 | 89 | 5.30 |
| sonnet 1k / 1k | 2 | 52 | 1.52 | 659 | 2,419 | 1,209 | 151 | 5.16 |
| sonnet 1k / 1k | 4 | 61 | 2.09 | 478 | 2,978 | 1,489 | 186 | 4.69 |
| sonnet 1k / 1k | 8 | 74 | 2.61 | 384 | 5,024 | 2,512 | 314 | 4.98 |
| sonnet 1k / 1k | 16 | 87 | 3.83 | 261 | 7,099 | 3,549 | 444 | 4.69 |
| sonnet 1k / 1k | 32 | 109 | 4.78 | 209 | 10,520 | 5,260 | 658 | 4.56 |
| sonnet 1k / 1k | 64 | 171 | 6.42 | 156 | 16,463 | 8,231 | 1,029 | 4.56 |
| sonnet 1k / 1k | 96 | 1,511 | 7.23 | 138 | 18,596 | 9,298 | 1,162 | 4.65 |
| sonnet 1k / 1k | 128 | 4,652 | 7.27 | 138 | 19,200 | 9,600 | 1,200 | 4.64 |
| sonnet 1k / 1k | 192 | 10,948 | 7.24 | 138 | 19,500 | 9,750 | 1,219 | 4.70 |
| sonnet 1k / 1k | 256 | 17,449 | 7.32 | 137 | 19,686 | 9,843 | 1,230 | 4.64 |
| sonnet 8k / 1k | 1 | 254 | 1.38 | 726 | 5,370 | 597 | 75 | 4.80 |
| sonnet 8k / 1k | 2 | 280 | 1.98 | 505 | 7,516 | 835 | 104 | 4.29 |
| sonnet 8k / 1k | 4 | 300 | 2.95 | 339 | 9,577 | 1,064 | 133 | 4.12 |
| sonnet 8k / 1k | 8 | 333 | 3.95 | 253 | 13,206 | 1,467 | 183 | 4.24 |
| sonnet 8k / 1k | 16 | 488 | 6.17 | 162 | 18,306 | 2,034 | 254 | 4.28 |
| sonnet 8k / 1k | 32 | 3,186 | 7.39 | 135 | 22,842 | 2,538 | 317 | 4.40 |
| sonnet 8k / 1k | 64 | 15,037 | 7.72 | 130 | 23,469 | 2,608 | 326 | 4.32 |
| sonnet 8k / 1k | 96 | 27,045 | 7.79 | 128 | 24,150 | 2,683 | 335 | 4.42 |
| sonnet 8k / 1k | 128 | 39,016 | 7.88 | 127 | 24,089 | 2,677 | 335 | 4.31 |
| sonnet 16k / 1k | 1 | 526 | 1.55 | 647 | 7,425 | 437 | 55 | 3.94 |
| sonnet 16k / 1k | 2 | 568 | 2.77 | 361 | 10,265 | 604 | 75 | 3.58 |
| sonnet 16k / 1k | 4 | 1,078 | 3.20 | 313 | 13,965 | 821 | 103 | 4.08 |
| sonnet 16k / 1k | 8 | 863 | 4.99 | 200 | 19,155 | 1,127 | 141 | 4.34 |
| sonnet 16k / 1k | 16 | 2,837 | 6.93 | 144 | 23,704 | 1,394 | 174 | 4.33 |
| sonnet 16k / 1k | 32 | 14,081 | 7.06 | 142 | 24,090 | 1,417 | 177 | 4.19 |
| sonnet 16k / 1k | 64 | 35,861 | 7.00 | 143 | 24,680 | 1,452 | 181 | 4.30 |
| sonnet 16k / 1k | 96 | 57,851 | 7.01 | 143 | 24,659 | 1,451 | 181 | 4.27 |
| sonnet 16k / 1k | 128 | 80,205 | 7.18 | 139 | 24,987 | 1,470 | 184 | 4.32 |
| sonnet 32k / 1k | 1 | 1,145 | 1.21 | 824 | 13,218 | 401 | 50 | 5.59 |
| sonnet 32k / 1k | 2 | 1,247 | 2.34 | 428 | 17,913 | 543 | 68 | 6.15 |
| sonnet 32k / 1k | 4 | 1,284 | 3.55 | 282 | 20,853 | 632 | 79 | 5.53 |
| sonnet 32k / 1k | 8 | 4,166 | 5.56 | 180 | 25,064 | 760 | 95 | 5.66 |
| sonnet 32k / 1k | 16 | 14,164 | 5.53 | 181 | 25,782 | 781 | 98 | 5.83 |
| sonnet 32k / 1k | 32 | 34,499 | 5.66 | 177 | 25,991 | 788 | 98 | 5.81 |
| sonnet 32k / 1k | 64 | 75,131 | 5.63 | 178 | 26,211 | 794 | 99 | 5.84 |
| sonnet 32k / 1k | 96 | 117,887 | 5.59 | 179 | 25,935 | 786 | 98 | 5.58 |
| sonnet 32k / 1k | 128 | 157,358 | 5.63 | 178 | 26,140 | 792 | 99 | 5.72 |

The model README has the sweep of 2026-12-24 at commit `4b1e5712`, which
gave 8,366 output tok/s at 96 requests. A second start of that build gave
8,686 at 256.

### B. First port against the Pallas build

Random prompts, 2026-12-19, one server start each. The Pallas build is
commit `a88219a5`. The first port is `7fd6ddda` with the Engram fix for
async scheduling. A second run of the Pallas build gave 126 tok/s for one
request; Sections 2 and 7 use that run. The ratios are from the unrounded
rates.

| Input / output | Concurrency | First port, output tok/s | Pallas build, output tok/s | Output | TTFT | TPOT |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1k / 1k | 1 | 72 | 124 | 1.73x | 3.8x lower | 1.73x lower |
| 1k / 1k | 8 | 442 | 736 | 1.67x | 4.3x lower | 1.62x lower |
| 1k / 1k | 32 | 1,019 | 1,870 | 1.83x | 4.2x lower | 1.79x lower |
| 1k / 1k | 64 | 1,387 | 2,763 | 1.99x | 4.0x lower | 1.98x lower |
| 8k / 1k | 1 | 58 | 117 | 2.02x | 4.1x lower | 1.89x lower |
| 8k / 1k | 8 | 240 | 546 | 2.28x | 3.8x lower | 2.18x lower |
| 8k / 1k | 16 | 321 | 799 | 2.49x | 4.0x lower | 2.44x lower |
| 8k / 1k | 32 | 368 | 1,057 | 2.87x | 5.5x lower | 2.67x lower |

### C. Speculative-decoding methods that were measured and not used

| Method | Result |
| :--- | :--- |
| Thirteen drafts with the SparseCore token memory | Wins only where the output repeats the prompt (HumanEval TPOT -24 %); elsewhere at most 6 % more tokens per step while a step of eight requests costs about 12 % more |
| A window length per program (13 drafts for one request, 7 from two) | 1.4 to 1.5 % slower on fresh prompts and Spec-Bench with the retrained correction |
| Thirteen drafts with a correction retrained for them | 3.5 % slower (paired TPOT) than seven drafts |
| A per-request memory written after each verify and read before the LM head (trained on 13,625 requests) | Validation cross-entropy 2.2005 against 2.1693 without it |
| A nearest-neighbor memory of the request's corrected slot states | Accepted drafts within 0.02 of the drafter's |
| The hidden correction fine-tuned per task | -0.3 to +1.6 % accepted drafts |
| A memory of other requests' texts | 0.97 to 1.04 times the tokens per step of the request's own memory |
| A window length chosen each step from recent acceptance | An oracle gains at most 2 % over the adaptive threshold |
| Reading all drafts in a few batched passes | Code acceptance at positions 4 to 7 fell, and code TPOT rose 10 to 32 % |
| SparseCore KV compaction inside the second path's 16-token programs | Wrong outputs at 16k tokens; the server refuses the combination at load |
| The correction retrained again with four more task types (2.4M training rows in all) | 2.2 % more accepted drafts offline, all of it on the new task types; served, it tied the first retrained correction (9,342 against 9,110 tok/s at 96 requests, 9,614 against 9,507 at 128, inside the spread between starts) |
| A draft count that follows the load (vLLM's batch-size schedule: 7 drafts up to 64 requests, 5 above) | 7,178, 8,705 and 9,622 tok/s at 64, 96 and 128 requests, below the best fixed count at each (Section 6) |

### D. Serving and kernel ideas that were measured and not used

| Idea | Result |
| :--- | :--- |
| Steps of 2,048 tokens with DFly (build of Dec 24) | 6,174, 6,763 and 6,842 output tok/s at 64, 128 and 256 requests against 6,626, 7,095 and 7,326 with 1,024-token steps |
| Steps of 768 tokens (build of Dec 24) | Prefill starves: 6,366 tok/s at 64 requests |
| Verify KV blocks of 256 or 1,024 tokens | The fixed cost per block dominates |
| Decode kernels with a smaller VMEM request | 48 % slower for one request: XLA then moves more weights into VMEM with blocking copies |
| FP8 weights converted in VMEM for the dense linears | Bit-exact, but the conversion doesn't overlap the matmul and cancels the halved bytes |
| XLA's reduce-scatter for the split streams | 68 µs at `[1024, 3072]`, as slow as a full all-reduce (66 µs); the Pallas ring phase takes 35 µs |
| The KV write inside the attention call at 1,024 tokens | 33.87 against 33.78 ms per forward; it stays for steps of up to 256 tokens |
| The fused gated output with one ring step's rows (128) per block | No faster than the kernel followed by the ring: the matrix units run shorter blocks slower |
| The all-gather fused into the kernel that reads its rows (64-row blocks) | 122 µs against 72 µs for the two kernels |
| The MoE's shared expert and up projection inside the reduce-scatter after the experts | 59.1 µs against 56.8 µs for the separate kernels at 1,024 tokens. Fusing a producer into the ring pays only when its compute takes longer than the ring |
| The gate and output weights stored `[in, out]` for the gated output | Bit-exact and 17 µs faster per call in a loop that reused one layer's weights; with each layer's own weights it tied, and in serving the call got slower (87 to 90 µs against 80 to 82 µs) |
| The shared expert's weights read from HBM by its kernel, where XLA prefetches them into VMEM | The gated output before it fell from 75 to 64 µs, the shared expert rose from 7.3 to 21.5 µs, and a chain of 8 layers got slower (7.22 against 6.71 ms) |
| An in-place merge of the SparseCores' selection words | 8.1 µs against 11 µs per sparse layer, and no shorter forward (30.29 against 30.20 ms) |
| Selector matmuls in the MoE kernel in place of its lane selects | Bit-exact; 7 µs slower per MoE layer at 96 requests |
| Extra programs of 640, 768 or 896 tokens | A SparseCore program halts at warm-up with each of them; the cause wasn't found |

### E. Sources for the hardware and price figures

Read on 2026-12-25, except the last row.

| Figure | Source | Quote |
| :--- | :--- | :--- |
| v6e compute, HBM, ICI | [TPU v6e](https://docs.cloud.google.com/tpu/docs/v6e), "System architecture" table | "Peak compute per chip (bf16) \| 918 TFLOPs", "HBM capacity per chip \| 32 GB", "HBM bandwidth per chip \| 1638 GBps", "Bidirectional inter-chip interconnect (ICI) bandwidth (per chip) \| 800 GBps" |
| v6e TensorCore | Same page, first paragraph of "System architecture" | "Each TensorCore contains two 256x256 matrix-multiply units (MXU), a 128x8 vector processing unit (VPU) with 128 lanes x 8 sublanes" |
| v6e usable HBM | Same page, note under the table | "On TPU v6e, usable HBM is 31.25 GiB out of 32 GiB of physical HBM per chip." |
| MXU formats, SparseCores | [System architecture](https://docs.cloud.google.com/tpu/docs/system-architecture-tpu-vm), "TPU chip" and "SparseCore" | "such as 8-bit integer on TPU v5e and v6e, and FP8 on TPU v5p and TPU7x"; "SparseCores are dataflow processors that accelerate models using sparse operations. ... v6e has two SparseCores per chip." |
| v6e-8 VM | [TPU v6e](https://docs.cloud.google.com/tpu/docs/v6e), "VM types" table | "8-chip VM \| 180 \| 1440 \| 2" (vCPUs, RAM in GB, NUMA nodes) |
| v6e prices | [Cloud TPU pricing](https://cloud.google.com/tpu/pricing), "Regional pricing", us-east1 row | "Trillium \| us-east1 \| South Carolina \| $2.70 \| $1.35 / 1 hour \| $1.89 / 1 hour \| $1.89 \| $1.22" |
| v6e Spot price | [Spot VMs pricing](https://cloud.google.com/spot-vms/pricing), "TPU Pricing", us-east1 | "Trillium \| $0.573957 / 1 hour" |
| H100 | [NVIDIA H100](https://www.nvidia.com/en-us/data-center/h100/), "Product Specifications", H100 SXM column | "GPU Memory \| 80GB", "GPU Memory Bandwidth \| 3.35TB/s", "BFLOAT16 Tensor Core* \| 1,979 teraFLOPS", "FP8 Tensor Core* \| 3,958 teraFLOPS", "* With sparsity", "NVIDIA NVLink: 900GB/s" |
| B200 memory | [NVIDIA DGX B200](https://www.nvidia.com/en-us/data-center/dgx-b200/), specifications table | "GPU \| 8x NVIDIA Blackwell GPUs", "GPU Memory \| 1,440 GB total, 64 TB/s HBM3e bandwidth" |
| B200 compute, NVLink | [NVIDIA HGX](https://www.nvidia.com/en-us/data-center/hgx/), specifications table, HGX B200 column | "FP16/BF16 Tensor Core \| 36 PFLOPS", "FP8/FP6 Tensor Core \| 72 PFLOPS", "Specification in Sparse. Dense is ½ sparse spec shown.", "NVLink GPU-to-GPU Bandwidth \| 1.8 TB/s" |
| GPU server prices | [Accelerator-optimized pricing](https://cloud.google.com/products/compute/pricing/accelerator-optimized), Iowa (us-central1) | "a3-highgpu-8g \| Nvidia H100 \| ... \| $88.490000119 / 1 hour \| ... \| $38.864383195 / 1 hour"; "a4-highgpu-8g \| Nvidia B200 \| ... \| N/A \| ... \| $56.7072 / 1 hour" |
| Model facts, GPU speed claim | [Hy4-flash-FP8 model card](https://huggingface.co/tencent/Hy4-flash-FP8), "Model Introduction" and "Optimization Approach" | "220B total parameters (including 64B Engram parameters) with just 12B active parameters per token"; "pushes decoding speed past **150 tokens/s**" |
| Engram on GPU servers | [vLLM recipe](https://recipes.vllm.ai/tencent/Hy4-flash), "Prerequisites" | "Engram tables are offloaded to host RAM by default" |
| Provider speeds and prices | OpenRouter providers page for `tencent/hy4-flash`, read at 02:39 UTC on 2026-12-24 | "Throughput is how fast the model writes (tokens per second — higher is better)." |

### F. Reproducing the measurements

`scripts/hy4_flash/` holds the scripts behind every number, and its README
maps each result to its script. From that directory, after
`./prepare_data.sh`:

```bash
# The sweep of Sections 1 and 9 with its profile of a full step: 1k inputs,
# then the long inputs on the same server.
C="1 2 4 8 16 32 64 96 128"
FINAL="TPU_HY4_DFLY_TREE=1 TPU_HY4_DFLY_TREE_MAX_CONTEXT=4096 TPU_GREEDY_TOP_TOKENS=1 TPU_HY4_SEQUENCE_PARALLEL=1"
CONCS="$C 192 256" SPEC_CONCS="1 32" PROFILE_CONC=96 ENV_EXTRA="$FINAL" \
  AFTER="L1= L8='$C' L16='$C' L32='$C' LS= bash bench_sweep.sh RPT" \
  dfx/sonnet_points.sh RPT
python3 sweep_tables.py RPT               # its table and plot points
python3 cost_model.py bench_hy4/sweep_RPT 1024 chat   # revenue and margins
K=6 CONCS="64 96 128" ENV_EXTRA="$FINAL" dfx/sonnet_points.sh K6R   # six drafts
dfx/agentic_drive.sh                      # the Claude Code session replay
dfx/qk_drive.sh; dfx/qf2_drive.sh         # DFly start and final on standard tasks
```

`dfx/pareto_drive.sh` made the sweep of Dec 24 (`P128S`). The one-request
profile comes from a request sent while the server's phased profiler runs
(`/start_profile` and `/stop_profile`).

The figures of this report:

```bash
python report/collect.py KIT EVALS report/measured.json   # needs xprof
python report/figures.py ../../docs/assets/hy4_flash/report
python report/animations.py ../../docs/assets/hy4_flash/report
python plot_pareto.py bench_hy4/pareto_RPT.csv \
  ../../docs/assets/hy4_flash/report/sonnet_pareto "TITLE"   # Figure 2
```

`KIT` is the folder that holds the sweeps and profiles (`bench_hy4/` and
`dfx/runs/` of `scripts/hy4_flash/` after the runs above), and `EVALS` the
folder with the first week's random-prompt results. `RPT` and `K6R` are
run names.

`report/measured.json` holds the measured numbers the charts use, and
`report/curated.json` the numbers copied from the model README and from the
two SparseCore experiment reports of 2026-12-20 and 2026-12-21, which are
kept with the benchmark kit. The model README
(`src/vllm_torchtpu/models/hy_v4_flash/README.md`) has the serving commands,
every setting and the full result tables.
