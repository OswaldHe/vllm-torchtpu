# Hy4-Flash on one TPU v6e-8 server: throughput, interactivity and cost

This report covers serving Tencent's
[Hy4-Flash](https://huggingface.co/tencent/Hy4-flash-FP8) with vLLM TPU on
one Cloud TPU v6e-8 VM (8 Trillium chips). The work ran from 2026-12-18 to
2026-12-28 on the branch `hy4-flash-v6e`. Every result is measured on that
VM with `vllm bench serve` or with the replay client in
`scripts/hy4_flash/`.

## Summary

- At concurrency 1, interactivity is 647 to 826 tok/s per user for inputs
  of 1k to 32k tokens and outputs of 1,024 tokens. The baseline build of
  Dec 18 had an interactivity of 73 tok/s per user on 1k-token inputs.
- The final configuration reaches its peak output throughput of 9,843
  tok/s at concurrency 256, where each user still receives 137 tok/s. With
  five draft tokens per step in place of seven, the server reaches 10,060
  output tok/s at concurrency 128.
- From the baseline build through the build of Dec 21, accuracy is 82.9 to
  83.4 % on MMLU-Pro. It is 96.8 to 96.9 % on ARC-Challenge and 80.3 to
  81.7 % on U-MATH. Later builds were checked with ARC-Challenge and with a
  paired comparison on 2,000 MMLU-Pro questions.
- Three parts of the default serving path run on the chip's SparseCores.
  They are the reads of n-gram embedding rows from host memory, a share of
  the top-k selection for sparse attention, and the gathers of selected KV
  entries. Each one saves time only when it runs while the TensorCore does
  other work.
- Six changes to the algorithm of the model's built-in drafter (DFly) raised
  the tokens per step by 15 to 31 % against the checkpoint's drafter,
  across seven task prompt sets at concurrency 1. They
  cut TPOT at concurrency 1 by 3.7 to 16.3 % with identical greedy outputs
  on all 280 test prompts (commit `e3af5ecc`, Dec 24).
- A server on a 3-year commitment costs $9.76 per hour. At OpenRouter's list
  price for Hy4-Flash, it earns $0.64 per hour more than it costs at
  concurrency 64 and $2.68 per hour more at concurrency 256, on the 1k / 1k
  workload. On chat prompts with five draft tokens per step, it earns $0.84
  per hour more than it costs at concurrency 128.
- On multi-turn coding-agent sessions, the server earns $9.12 per hour at
  OpenRouter's list price with 64 sessions in flight. A Spot server costs
  $4.59 per hour, so the margin is $4.53 per hour.

![Output throughput against interactivity for five builds](../assets/hy4_flash/report/pareto_1k_builds.png)

*Figure 1. Output throughput of the whole server (tok/s) against
interactivity (output tok/s per user) for five builds. The workload is 1,024
input tokens and 1,024 output tokens per request. Each line is one build,
and each marker is one concurrency. Gray labels give the lowest and the
highest concurrency of a line, in requests. Black labels give the
concurrency, the output throughput and the interactivity of five points of
the final configuration (the blue line). The y axis is a log scale. The two
builds of Dec 18 and Dec 19 ran random prompts, and the other three ran
sonnet prompts. Without speculative decoding the prompt text doesn't change
the throughput.*

### Terms

| Term | Meaning |
| :--- | :--- |
| Concurrency | The number of requests in flight at one time. `vllm bench serve --max-concurrency N` keeps N requests open and sends a new request when one finishes. "Concurrency 96" means 96 requests in flight |
| ISL / OSL | Input and output sequence length of a request, in tokens. "1k / 1k" means 1,024 input tokens and 1,024 output tokens. In the same way 8k is 8,192 tokens, 16k is 16,384 tokens and 32k is 32,768 tokens |
| Inter-token latency | The median time between two streamed response chunks, in ms. One chunk is one step, so it is the time of a step |
| Row | One token position in a step's batch. A request with 7 draft tokens takes 8 rows of a step |
| Collective | An operation across all 8 chips: an all-reduce, a reduce-scatter or an all-gather |
| Forward pass | One run of a compiled model program on the 8 chips. The target forward pass runs the 42-layer model, and the drafter forward pass runs the drafter |
| TTFT | Time to first token: the time from sending a request to its first output token, in ms. The tables give the median over requests |
| TPOT | Time per output token after the first one, in ms. The tables give the median over requests unless the text says mean |
| Interactivity (tok/s per user) | 1,000 / median TPOT in ms: the rate at which one user receives output tokens |
| Output throughput (tok/s) | All output tokens of a run divided by its duration, for the whole 8-chip server. At concurrency 1 it is usually below the interactivity, because it counts the time to first token and follows the mean TPOT |
| Total throughput (tok/s) | Input tokens plus output tokens of a run divided by its duration, for the whole server |
| Baseline build | Commit `7fd6ddda` of Dec 18: the first build that generated correct text, before any of the optimizations of Section 4 |
| Final configuration | The serving settings of the final sweep of Dec 26 (Section 7): 7 draft tokens per step with the changes of Section 6. The final build is its code, commit `b2890a2e` |
| Pallas build | Commit `a88219a5` of Dec 19: the first build in which every block of a decoder layer is a Pallas kernel |
| Prefill chunk | Up to 1,024 prompt tokens of one request that the server processes in one step |
| Draft tree | The draft tokens of one step arranged as a tree, the usual name in tree-based speculative decoding. Here the tree is the chain of draft tokens plus one branch, which starts with the drafter's runner-up token at one draft position. The target verifies the whole tree in one step (Section 6) |
| Tokens per step | The output tokens a request gains in one decode step with speculative decoding: its accepted draft tokens plus one. vLLM reports it as the acceptance length |
| Sonnet prompts | Slices of vLLM's `sonnet.txt` benchmark text, cut to 1k, 8k, 16k or 32k tokens |
| Random prompts | Prompts of random tokens from `vllm bench serve`'s `random` dataset. The builds up to Dec 21 were measured with them |
| Step | One forward pass of the model over every running request. The server batches at most 1,024 tokens in a step |
| Program | A compiled forward pass for one token count (16, 32, 64, ... 1,024). A step runs the smallest program that fits |
| TensorCore | The chip's main processor: matrix units (MXU), a vector unit (VPU) and a scratch memory (VMEM) |
| SparseCore | A second, smaller processor on the chip for gathers, scatters and copies |
| HBM | High-bandwidth memory: the chip's main memory, where weights and the KV cache are |
| DMA | Direct memory access: an asynchronous copy between memories, chips or the host |
| XLA, Pallas | XLA is the compiler that runs the model's graph on the TPU. Pallas is the JAX layer for hand-written TPU kernels |
| All-reduce | Summing a tensor's per-chip parts so that every chip has the total. A reduce-scatter leaves each chip one slice of the total, and an all-gather gives every chip all slices |
| MoE | Mixture of experts: each token runs through 16 of a layer's 512 expert MLPs |
| iHC | The model's residual path: four parallel residual streams per token that are mixed around every block |
| Sparse (DSA) layer, IndexPool | An attention layer that reads only selected positions of the context. IndexPool is the part that scores the context and selects them |
| Window (SWA) layer | An attention layer that reads the last 512 tokens |
| Engram | Embeddings of the last 2 or 3 tokens, read from large hashed tables |
| DFly, draft, verify window | The model's built-in drafter for speculative decoding. It proposes draft tokens, and the model verifies a request's last token and its drafts (the verify window) in one forward pass |

## Contents

1. [Pareto frontier](#1-pareto-frontier)
2. [Throughput over time](#2-throughput-over-time)
3. [The model, the chip, and GPUs](#3-the-model-the-chip-and-gpus)
4. [Optimizations](#4-optimizations)
5. [SparseCore](#5-sparsecore)
6. [Speculative decoding: changes to the algorithm](#6-speculative-decoding-changes-to-the-algorithm)
7. [Results and evaluation](#7-results-and-evaluation)
8. [Profile analysis](#8-profile-analysis)
9. [Profit analysis](#9-profit-analysis)
10. [Appendix](#appendix)

## 1. Pareto frontier

The plots use the axes of SemiAnalysis's InferenceX charts. The x axis is
interactivity in output tok/s per user (1,000 / median TPOT in ms). The y
axis is the token throughput of the whole 8-chip server in tok/s. Each
marker is one concurrency. A higher concurrency moves the server up and to
the left: more throughput and less interactivity.

### Fixed sequence lengths

The final configuration (Section 7 lists its settings) was measured on one
server start at commit `b2890a2e` on Dec 26. The 1k / 1k workload ran at
concurrency 1, 2, 4, 8, 16, 32, 64, 96, 128, 192 and 256. The 8k / 1k,
16k / 1k and 32k / 1k workloads ran at concurrency 1 to 128.

![Total throughput against interactivity for ISL 1k, 8k, 16k and 32k](../assets/hy4_flash/report/sonnet_pareto_total.png)

![Output throughput against interactivity for ISL 1k, 8k, 16k and 32k](../assets/hy4_flash/report/sonnet_pareto_output.png)

*Figure 2. Total throughput (input + output tok/s, top) and output
throughput (tok/s, bottom) of the whole server against interactivity (tok/s
per user). Each line is one input length with 1,024 output tokens. Each
marker is one concurrency in requests. The right end of each line is
concurrency 1. The left end is concurrency 256 for 1k input tokens and
concurrency 128 for the longer inputs. A filled marker is on the Pareto
frontier of its
line. A hollow marker is a point that another concurrency of the same line
beats on both axes. The y axes are log scales.*

Appendix A lists all 38 measured points (11 for 1k / 1k and 9 for each of
the other three workloads).

What the curves show:

- **Concurrency 1: the highest interactivity.** One request in flight
  receives 647 to 826 output tok/s, depending on the input length. On the
  1k / 1k workload the output throughput is 715 tok/s at concurrency 1. It
  was 581 tok/s in the sweep of Dec 24, so it rose by 23 %. Two things
  changed. First, a decode step now takes 7.20 ms where it took 7.66 ms
  (the mean TPOT times the tokens per step). Second, the drafter averaged
  5.30 tokens per step on this point's 16 prompts, against 4.57 tokens per
  step on Dec 24. The second change comes from the generated text, which
  differs between the two builds. Several changes of
  Section 4 add floating-point terms in another order. A few near-tied
  tokens then differ, and greedy decoding generates another continuation.
  Only the 6 % shorter decode step (7.66 ms to 7.20 ms) carries over to
  other prompts.
- **Concurrency 2 to 64: a trade of interactivity for throughput.** On the
  1k / 1k workload the line is close to straight on the log axis. Each
  doubling of the concurrency lowers the interactivity by a fifth to a
  third and raises the output throughput by 23 to 69 %. At concurrency 32 a
  user still receives 209 tok/s. The highest median output throughput per
  request of an API provider on OpenRouter is 119 tok/s (Fireworks Spot,
  Section 7).
- **Concurrency 96 and above: the step is full.** Every step then holds
  1,024 tokens, the most the server batches. A request with 7 draft tokens
  takes 8 of those tokens, and the prefill chunks of arriving requests take
  the rest. The server log shows 80 to 87 requests running at a time while
  the other requests wait in the queue. About 77 of the running requests
  decode at a time (9,843 output tok/s times a mean TPOT of 7.84 ms), and
  the rest are in their prefill. Output throughput stops near 9,800 tok/s
  and interactivity stops near 138 tok/s per user. Only TTFT keeps growing:
  it is 1.5 s at concurrency 96 and 17.4 s at concurrency 256. The best
  operating range for chat traffic is concurrency 64 to 96. Fewer draft
  tokens per step move this limit. With 5 draft tokens per step, the server
  reaches 10,060 output tok/s at concurrency 128, with an interactivity of
  117 tok/s per user (Section 6).
- **Long inputs: the prefill rate is the limit.** With 8k or more input
  tokens per request, total throughput stops at about 25,000 tok/s. It is
  24,150 tok/s for 8k / 1k at concurrency 96 and 26,211 tok/s for 32k / 1k
  at concurrency 64. That is the prefill
  rate. The server prefills one 1,024-token chunk per step, and such a step
  takes about 41 ms (1,024 tokens / 25,000 tok/s). On Dec 24 the limit was
  about 21,500 tok/s. The KV cache holds 260,096 tokens. That is room for
  28 requests of the 8k / 1k workload, 14 requests of 16k / 1k or 7
  requests of 32k / 1k. Further requests wait for cache space. Their TTFT
  grows, and no other metric changes.

### Coding-agent sessions (AgentX traces)

AgentX is the InferenceX scenario that replays recorded coding-agent
sessions. We replayed the main agent's requests from SemiAnalysis's Claude
Code traces (`semianalysisai/cc-traces-weka-062126`). The replay uses the 85
sessions that fit a context of 131,072 tokens. Their mean input is 73,000
to 83,000 tokens per turn. Each concurrency slot plays one session turn by
turn without think time, so concurrency N means N sessions in flight. The
replay ran on the builds of Dec 24 and wasn't repeated on the final build.
Section 9 gives the revenue of a later replay with 64 sessions in flight.

![Total throughput against interactivity, Claude Code sessions](../assets/hy4_flash/report/agentic_pareto_total.png)

*Figure 3. Total throughput of the whole server (input + output tok/s)
against interactivity (tok/s per user) for the session replay. The three
lines are prefix caching off (blue circles), prefix caching on (orange
squares), and prefix caching on with host KV offload (green triangles).
Each marker is one concurrency in sessions, and the labels give the
concurrency at both ends of a line. A filled marker is on the Pareto
frontier of its line. A hollow marker is a point that another concurrency
of the same line beats on both axes. The y axis is a log scale and the x
axis is linear. The replay ran 85 sessions on the builds of Dec 24.
Appendix G lists the points.*

- Without prefix caching, every turn prefills its whole history. Total
  throughput stays near 12,000 tok/s, and TTFT is 5.5 s even at concurrency
  1.
- With prefix caching, sessions at concurrency 1 or 2 read 91 % of their
  input tokens from the cache. At concurrency 1, TTFT falls from 5,498 ms
  to 214 ms. From concurrency 4
  the sessions need more KV memory than the KV cache in HBM has, and they
  evict each other. That server's KV cache held 304,128 tokens at its
  131,072-token context limit.
- With host offload, evicted KV blocks move to a 600 GB store in host
  memory and come back on the session's next turn. At concurrency 4 to 32,
  total throughput is 44,000 to 51,000 tok/s and interactivity is 225 to
  242 tok/s per user.
- A later change to long-context decode (KV compaction at concurrency 1,
  Section 5) was measured in a separate 300 s replay with prefix caching on
  and no host offload. Interactivity at concurrency 1 rose from 379 tok/s
  per user without compaction to 451 tok/s per user with it.

### Interactivity at concurrency 1 by workload

| Workload at concurrency 1 | Interactivity (tok/s per user) | TTFT (ms) |
| :--- | ---: | ---: |
| JSON output (json-mode-eval), earlier build | 943 | 35 |
| Sonnet prompts, 1k input tokens | 826 | 41 |
| Sonnet prompts, 32k input tokens | 824 | 1,145 |
| Sonnet prompts, 8k input tokens | 726 | 254 |
| Python code instructions, earlier build | 699 | 25 |
| Sonnet prompts, 16k input tokens | 647 | 526 |
| MMLU-Pro answers with reasons, earlier build | 641 | 29 |
| Spec-Bench, 13 categories of chat prompts | 488 | 26 |
| Claude Code session, 80,000 tokens of cached history, earlier build | 432 to 451 | 204 |
| Translation, WMT16 German to English, earlier build | 437 | 25 |
| XSum summaries, earlier build | 420 | 35 |
| Creative writing, earlier build | 319 | 24 |

Each TTFT is the median over the requests of its row. The task prompts and
the Spec-Bench prompts are far shorter than 1k tokens, so their TTFT is
below the 41 ms of the 1k sonnet prompts. The sonnet and Spec-Bench rows
are from the final sweep. The rows marked
"earlier build" are from the builds of Dec 24 (the task prompts at commit
`e3af5ecc`) and weren't measured again.

The spread comes from the tokens per step. A decode step takes about
the same time on every workload. It yields 5.9 tokens per step on JSON
output and 2.3 tokens per step on creative writing (Section 7).

## 2. Throughput over time

![Output throughput after each build at concurrency 1, 64 and 96](../assets/hy4_flash/report/trajectory.png)

*Figure 4. Output throughput of the whole server (tok/s) on the 1k / 1k
workload after each build, at concurrency 1 (top), concurrency 64 (middle)
and concurrency 96 (bottom). Blue points run without speculative decoding,
where the prompt text doesn't change the throughput. The x axis lists the
builds in date order with the change of each build. The orange point is the
first build with the DFly drafter, on random prompts sampled at temperature
0.9. Green points are builds with DFly on sonnet prompts with greedy
decoding. The y axes are linear. The build of Dec 21 has no point, because
it was measured on other prompts. Appendix H lists every build with its
commit and its numbers.*

All builds were measured on the 1k / 1k workload. They fall into five
phases:

1. **Baseline (Dec 18).** The baseline build generated correct text at an
   output throughput of 72 tok/s at concurrency 1. Most of its time went to
   operations that the v6e runs slowly: FP8 matmuls and gathers.
2. **One kernel per block (Dec 19).** Each block of the model became one
   Pallas kernel. Output throughput was 1.7 to 2.0 times higher at
   concurrency 1 to 64, and TTFT was 3.8 to 4.3 times lower.
3. **No host round trip in the step (Dec 20).** The device stopped waiting
   for the host between steps, and collectives moved into the kernels that
   produce their inputs. Output throughput at concurrency 1 rose from 126
   to 220 tok/s.
4. **Speculative decoding, then a full step (Dec 20 to 24).** The drafter
   raised the output throughput at concurrency 1 by 2.7 times, from 221 to
   587 tok/s. The later work raised its tokens per step and cut the time of
   a full 1,024-token step. Output throughput at concurrency 96 rose on
   Dec 24 alone from 6,936 tok/s, before that day's first change, to 8,366
   tok/s in that day's sweep. At concurrency 1 the output throughput fell
   from 638 tok/s on Dec 23 to 581 tok/s on Dec 24. The iHC streams were
   split across the chips on Dec 24 (Section 4). That change alters the
   text that this point's 16 prompts generate, and the new text yields
   fewer tokens per step.
5. **Faster kernels for the full step (Dec 25 to 26).** Thirteen commits
   made four kinds of change (Section 4). They merged kernel calls. They
   moved collectives into the kernels around them. They halved the bytes of
   the MoE collectives. They placed the experts by co-activation. A forward
   pass at concurrency 96 fell from 34.5 ms to 30.5 ms. The output
   throughput at concurrency 96 rose from 8,370 tok/s to 9,298 tok/s. Two
   server starts of one build differ by up to 3 % in output throughput. The
   rows at concurrency 1 also move with the text
   that their 16 prompts generate (Section 1).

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
| Feed-forward | Layer 0 is a dense MLP with 13,824 hidden dimensions; 41 LatentMoE layers: 512 routed experts in a 1,536-dim latent space, top-16 per token, 1 shared expert |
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
- **Three kinds of irregular work.** IndexPool picks the top 511 of
  thousands of scores per token. Sparse attention reads scattered KV groups.
  Engram reads hashed rows from 127 GB of tables. These are the candidates
  for the SparseCores.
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
| HBM | 32 GiB physical (31.25 GiB usable), 1,638 GBps |
| Inter-chip interconnect (ICI) | 800 GBps bidirectional, 4 links per chip, 2D torus |
| SparseCores | 2; each has 16 vector subcores of 8 lanes and 1 scalar subcore |
| Host link | PCIe Gen5 x8 |

![Diagram of a v6e host](../assets/hy4_flash/report/v6e_tpu_host.png)

![Diagram of a SparseCore and the TensorCore inside a TPU chip](../assets/hy4_flash/report/tpu_chip_cores.png)

*Figure 6. Top: one v6e host, from Google Cloud's
[TPU v6e page](https://docs.cloud.google.com/tpu/docs/v6e) (© Google,
CC BY 4.0, unchanged). The green lines are the ICI links between the 8
chips. Each of the two CPUs connects to 4 chips by PCIe and forms one NUMA
node with them. The dashed boxes mark the 1-chip and 4-chip VM types. The
v6e-8 VM of this report holds all 8 chips. Bottom: inside one chip, from
the JAX documentation's
[SparseCore page](https://docs.jax.dev/en/latest/pallas/tpu/sparsecore.html)
(© The JAX Authors, Apache 2.0, unchanged). The TensorCore and every
subcore of a SparseCore have their own VMEM. The orange arrows are DMAs to
and from HBM. The diagram draws one SparseCore. A v6e chip has one
TensorCore and two SparseCores, and each SparseCore has 16 vector subcores
and one scalar subcore.*

A Pallas kernel runs on a chip's TensorCore or on its SparseCores. It moves
data with DMAs between HBM, VMEM, host memory (over PCIe) and other chips
(over ICI).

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

| Property, per accelerator (unit) | TPU v6e | NVIDIA H100 SXM | NVIDIA B200 |
| :--- | ---: | ---: | ---: |
| Peak bf16 compute, dense (TFLOPS) | 918 | not published | 2,250 |
| Peak bf16 compute, with sparsity (TFLOPS) | not published | 1,979 | 4,500 |
| Peak FP8 compute, dense (TFLOPS) | 0 (the MXU takes no FP8) | not published | 4,500 |
| Peak FP8 compute, with sparsity (TFLOPS) | 0 (the MXU takes no FP8) | 3,958 | 9,000 |
| Memory (GB) | 32 | 80 | 180 |
| Memory bandwidth (GB/s) | 1,638 | 3,350 | 8,000 |
| Chip-to-chip link | ICI | NVLink | NVLink |
| Chip-to-chip link bandwidth (GB/s) | 800 | 900 | 1,800 |
| Second processors for irregular work (count) | 2 (SparseCores) | 0 | 0 |
| 8-accelerator server, on demand (USD per hour) | 21.60 | 88.49 | not offered |
| 8-accelerator server, 3-year commitment (USD per hour) | 9.76 | 38.86 | 56.71 |

Each row uses one unit. The sources write 1,000 TFLOPS as 1 PFLOPS and
1,000 GB/s as 1 TB/s, and Google writes GB/s as GBps. The B200 figures per
GPU are NVIDIA's totals for 8 GPUs divided by 8. NVIDIA gives the B200
compute with sparsity and says that dense is half of it. Its H100 page
gives compute with sparsity only. TPU prices are for us-east1, and GPU
prices are for us-central1 (`a3-highgpu-8g` and `a4-highgpu-8g`).

What the differences mean for this model:

- **Memory.** Eight v6e chips have 250 GiB of usable HBM. The 155.5B
  backbone parameters take 156 GB (145 GiB) at one byte each, so they fit.
  The Engram tables (63.5B values in bf16) take 127 GB (118 GiB) more and
  don't fit. The tables stay in
  host memory, and the kernels read rows with DMAs (Section 4). vLLM's GPU
  recipe also keeps Engram in host memory by default. The KV cache gets
  what is left: 260,096 tokens.
- **No FP8 matmul.** The checkpoint is FP8, and the v6e MXU doesn't take
  FP8. The dense FP8 linear layers load as bf16. The routed experts stay FP8 in
  HBM, which halves the bytes a step reads, and the MoE kernel feeds them to
  bf16 matmuls after it copies them into VMEM.
- **Bandwidth per dollar.** The MoE step is bound by memory bandwidth. Eight
  v6e chips read 13.1 TB/s for $9.76 per hour on a 3-year commitment. That
  is 1.34 TB/s per dollar of hourly server cost. On their 3-year prices,
  eight H100s give 0.69 TB/s per dollar of hourly server cost and eight
  B200s give 1.13 TB/s per dollar of hourly server cost.
  These figures are arithmetic from the table, and the two price lists are
  for different regions.
- **Links.** The v6e's 800 GB/s is the two-way total of a chip's four
  links. NVLink's figure is per GPU, so the figures in that row aren't on
  one basis. On this server, collectives took 22 % of a 1,024-token forward
  pass at concurrency 96 on Dec 25. They take 15 % in the final build, plus
  the reduce-scatter that now runs inside the attention output kernel. Much
  of Section 4 targets them.
- **Software path.** The model card reports that megakernels, 4-bit
  quantization and the drafter push decoding "past 150 tokens/s". It
  doesn't name the hardware, the prompts or the concurrency, so the figure
  isn't a controlled comparison. This report measured no GPU throughput.
  The v6e server keeps the FP8 checkpoint. Its measured interactivity at
  concurrency 1 is 647 to 826 tok/s per user on sonnet prompts. Section 7
  compares the server with API providers on live traffic.

## 4. Optimizations

Each item gives what changed, why, and what it gained. The gains are
measured on the served model unless the text says microbenchmark.

### Getting the baseline build to correct outputs and a usable throughput

- **FP8 dense linear layers as bf16.** XLA ran matmuls with FP8 weights at under
  100 GB/s on v6e. In a profile of the first build that produced correct
  text, they took 5.7 of the 15.7 ms of a decode step. The three dense
  linear layers of each attention layer (`q_b_proj`, `linear_gate` and `o_proj`)
  now load as bf16.
- **Cache layout for the TensorCore.** The shared sparse-attention code
  defaults to a SparseCore gather that needs 16-lane SparseCores. The v6e has
  8 lanes. The model's kernels read and write the caches in a layout the
  TensorCore streams.

### One Pallas kernel per block

The baseline build ran IndexPool and the iHC mix as XLA ops and moved MoE
rows with gathers. The Pallas build (commit `a88219a5`) replaced them with
Pallas kernels. In that build, each block is one kernel that keeps its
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

Against the baseline build, output throughput was 1.67 to 2.87 times higher
and TTFT was 3.8 to 5.5 times lower. These ranges cover the 1k / 1k
workload at concurrency 1 to 64 and the 8k / 1k workload at concurrency 1
to 32 (appendix B).

The MoE kernel carries most of a step, so it got the most work:

- An expert's weights (7.1 MB of FP8) are copied from HBM into VMEM once per
  step. Three buffers let two experts' copies run ahead of the one that
  computes.
- In a step of up to 64 tokens, every token goes through every routed
  expert, and the tokens that don't route there are selected out. In a step
  of more than 64 tokens, one-hot matmuls move each expert's tokens into
  tiles of 128 rows and back. No sort runs in either case.
- A padding row routes to no expert, so a decode step loads only the experts
  its real tokens use.

![Three VMEM buffers hold the weights of the expert that computes and of the next two](../assets/hy4_flash/report/moe_expert_pipeline.png)

*Figure 7. The MoE kernel's three VMEM buffers. A hatched bar is the DMA
of one expert's 7.1 MB of FP8 weights from HBM into a buffer. A solid bar
is that expert's matmuls. While one expert computes, the copies of the next
two experts are in flight, so the matmuls don't wait for HBM. The x axis is
time and isn't to scale.*

### Kernel tuning

Once every block was a kernel, five smaller changes merged calls or removed
work inside them. Only the first one changes outputs.

- **One attention call per layer.** A layer ran up to three attention
  calls: decode rows, verify windows and prefill rows. One call now runs
  them as phases, and a verify window reads 640 keys instead of 1,024. At
  concurrency 96 the attention kernels took 5.1 to 5.6 ms of a forward pass
  instead of 5.9 to 6.9 ms. The softmax sums run in another order, so greedy
  outputs differ. Accuracy held (Section 7).
- **The KV write inside the attention call.** In steps of up to 256 tokens,
  the attention call also writes the step's keys into the caches. A decode
  step at concurrency 1 fell from 7.54 ms to 7.36 ms.
- **Eight IndexPool tiles per matmul.** The pooled-key update stacks eight
  tiles into one 512-row projection. At concurrency 96 it takes 28 µs per
  sparse layer instead of 68 µs.
- **Less vector work per attention block.** The prefill kernel stores one
  lane of softmax state instead of 128, and it reads each block's mask in
  one pass instead of four. A 1,024-token prefill chunk at 24,500 tokens of
  context fell from 46.6 ms to 42.7 ms.
- **Engram rows built by a kernel.** A kernel replaced XLA's relayout copies
  of the Engram rows. For 1,024 tokens it takes 21 µs instead of 96 µs.

### Removing the host from the step

A profile of a decode step at concurrency 1 showed the chips idle for more
than a third of the step. Engram hashed the newest token on the host, so
each step waited for the last step's sampled token to travel to the host
and back.

Now the host stages only where each token's n-gram ids come from. A kernel
hashes the newest token on the device, and another kernel copies the rows
from pinned host memory as 4 KiB tiles. On the 1k / 1k workload, TPOT fell
from 7.9 ms to 5.1 ms at concurrency 1 and from 22.7 ms to 18.4 ms at
concurrency 64. TTFT for 8k input tokens at concurrency 1 fell from 451 ms
to 354 ms.

![Decode steps at concurrency 1 with the Engram hash on the host and on the device](../assets/hy4_flash/report/engram_host_round_trip.png)

*Figure 8. Decode steps at concurrency 1 on the 1k / 1k workload, without
speculative decoding. The x axis is time in ms. Top: the host hashes the
newest token, so the chips are idle between two forward passes while the
sampled token goes to the host and the Engram rows come back. Bottom: a
kernel hashes the token and a kernel reads the rows by DMA inside the
forward pass. The length of one step is the measured TPOT, 7.9 ms before
and 5.1 ms after. The idle part is drawn as the difference of the two.*

Stacking the small per-layer tensors (norm weights, gates, sinks, biases)
into one buffer per name cut the compiled forward pass's inputs from 1,587 to
939. That shortened each launch by 0.2 ms.

### Collectives

Each layer sums two tensors across the 8 chips. Four changes cut that cost:

![The two rounds of a two-shot all-reduce on 8 chips and the time of each phase](../assets/hy4_flash/report/two_shot_all_reduce.png)

*Figure 9. A two-shot all-reduce on 8 chips. Top: each column is one chip
and each row is one of 8 slices of the tensor. A pale cell is a chip's own
partial sum, and a dark cell is the sum over all chips. In round 1
(reduce-scatter), every chip sends each other chip one slice, so chip i
ends with the full sum of slice i. In round 2 (all-gather), every chip
sends its summed slice to all other chips. Bottom: the measured time in µs
of each phase, for a tensor of 16 rows x 3,072 values when the all-reduce
is a kernel of its own. Inside the kernel that computes the tensor, the
call takes 2.2 to 3.4 µs less.*

- **A kernel per size.** Every bf16 all-reduce runs a Pallas kernel that
  moves data chip to chip with remote DMAs. For a tensor of up to 768 KiB
  it is a two-shot all-reduce. In the first round every chip sends each
  other chip one slice (reduce-scatter). In the second round every chip
  sends its summed slice to all other chips (all-gather). The small MoE
  output of a decode step uses a one-shot all-reduce, where every chip
  sends its whole tensor to every other chip. Larger tensors go around a
  ring along the chips' links in both directions. In a microbenchmark of a
  decode step's tensor, the two-shot all-reduce took 9.6 µs and XLA's own
  all-reduce took 13.2 µs.
- **All-reduce inside the producer.** As a kernel of its own, a two-shot
  all-reduce of a tensor of 16 rows x 3,072 values took 10.8 µs. A barrier
  that makes sure every chip's kernel has started took 3.3 µs of that. The
  reduce-scatter round took 3.3 µs, the all-gather round took 3.7 µs, and
  the launch took the rest. The kernel that computes the tensor now signals
  the barrier at its own start and sends the result from VMEM. That saved
  2.2 to 3.4 µs on each of the 83 fused calls of a decode step.
- **Expert placement.** The all-reduce after an MoE layer waits for the chip
  whose experts got the most tokens. A placement of the 512 experts onto the
  8 chips, fitted on routing counts of real text and random tokens, cut that
  wait in a 1,024-token prefill step from 1.74 ms to 0.74 ms. Output
  throughput rose 1.3 to 3.5 % on the 1k / 1k workload at concurrency 1 to
  64 and on the 8k / 1k workload at concurrency 1 to 32.
- **Co-activated experts on different chips.** That placement balanced how
  often each chip's experts are used. A small step waits for the chip that
  touches the most experts in that step. On recorded decode steps at
  concurrency 1, the busiest chip touched 11.66 experts per layer with that
  placement and 11.72 experts with a random placement. The mean chip
  touched 7.89 experts. The current placement is fitted on which experts
  fire in the same step. Random pair swaps lower the busiest chip's count
  per step and keep each chip's use level. On held-out prompts the busiest
  chip touches 11.02 experts per layer. At concurrency 96 the slowest
  chip's MoE kernel fell from 331 µs to 325 µs per layer. Output throughput
  at concurrency 96 was 9,182 tok/s with the new placement. Two server
  starts of the same code with the old placement gave 8,941 tok/s and
  9,051 tok/s. Two server starts differ by up to 3 % in output throughput,
  so the kernel time is the more reliable number. The experts' sums run in
  another order, so outputs change. Paired per question, ARC-Challenge
  accuracy changed by -0.17 ± 0.24 percentage points (± is the 95 %
  confidence interval). Accuracy on the first
  2,000 MMLU-Pro questions changed by 0.00 ± 1.28 percentage points.

### Splitting the iHC streams across chips

Without the split, every chip mixed the four streams of every token. One
mix took 34.5 µs in a 1,024-token step. The 84 mixes of a forward pass took 2.9
ms of its 37.8 ms.

```mermaid
flowchart TB
  subgraph before["Before the split: every chip holds every token's streams"]
    direction LR
    b1["attention or MoE<br/>partial sum"] --> b2["all-reduce<br/>all rows to all chips"] --> b3["iHC mix<br/>all rows, 4 streams"]
  end
  subgraph after["After the split: each chip holds the streams of an eighth of the tokens"]
    direction LR
    a1["attention or MoE<br/>partial sum"] --> a2["reduce-scatter<br/>each chip keeps its rows"] --> a3["iHC mix<br/>1/8 of the rows"] --> a4["all-gather<br/>mixed rows, 1 stream"]
  end
  before ~~~ after
  style b3 fill:#e65100,color:#fff
  style a3 fill:#2e7d32,color:#fff
  style b2 fill:#1565c0,color:#fff
  style a2 fill:#1565c0,color:#fff
  style a4 fill:#1565c0,color:#fff
```

*Figure 10. One block's output in a step of 512 tokens or more, before the
split (top box) and after it (bottom box). Blue boxes are collectives. The
orange box is the mix of all rows on every chip, and the green box is the
mix of an eighth of the rows. The ring all-reduce already runs as a
reduce-scatter phase and an all-gather phase. The split runs the two phases
as separate kernels and puts the mix between them.*

- In steps of 512 tokens or more, each chip keeps the four streams of its
  own eighth of the tokens. The mix fell from 34.5 µs to 5.5 µs per call.
  The two collective phases together cost 0.5 ms more per step than the
  all-reduces did, and the small ops around the mix took 0.6 ms less. A
  full forward pass at concurrency 96 fell from 37.8 ms to 35.2 ms.
- Each MoE layer also routes its own rows before the all-gather. The
  gather carries the routing (16 expert ids and 16 weights per row) in the
  same ring steps. The routing kernel fell from 0.75 ms to 0.22 ms per
  step, and the router's matmul fell by 0.15 ms. The forward pass at
  concurrency 96 fell to 34.5 ms.
- With the split alone, output throughput on the 1k / 1k workload rose at
  three concurrencies. It rose from 7,297 tok/s to 7,547 tok/s at
  concurrency 64. It rose from 7,939 tok/s to 8,278 tok/s at concurrency
  96. It rose from 8,001 tok/s to 8,454 tok/s at concurrency 128. The lower
  figures are a control run of the same build without the split.
  With the routing change, two server starts gave 8,766 tok/s and 8,675
  tok/s at concurrency 128. At concurrency 96 they gave 8,370 tok/s and
  8,336 tok/s.
- The sums round in another order, so greedy outputs differ in the last
  bits. Paired per question, ARC-Challenge accuracy stayed at 96.93 %.
  Accuracy on the first 2,000 MMLU-Pro questions changed by +0.95
  percentage points (95 % confidence interval ±1.23 percentage points).

Four later changes cut what the split's two ring phases carry and what runs
between them:

- **The attention output and its reduce-scatter in one kernel.** The gated
  output ran as one kernel and its reduce-scatter as the next kernel. One
  kernel now computes the row blocks in the order the ring adds them, the
  rows of two ring steps (256 rows) at a time. Each block's matmuls run
  while the previous sums cross the links. A microbenchmark at 1,024
  tokens gives the wall time per call of a loop. A window layer's 8 heads
  take 81 µs instead of 99 µs, and a sparse layer's 4 heads take 56 µs
  instead of 70 µs. Section 8 gives the kernel's device times, alone and
  in the served model. The result is the same to the bit. A forward pass at
  concurrency 96 fell from 33.44 ms to 32.87 ms.
- **MoE rows in the experts' latent width.** In split steps of 1,024 tokens
  or more, each chip projects its own rows to the routed experts' 1,536-dim
  latent before the all-gather. The reduce-scatter after the experts
  carries the latent sums. Both rings move half the bytes. The up
  projection and the shared expert then run on each chip's own rows. For
  that, every chip keeps the shared experts' full weights (1.1 GiB). The
  KV cache therefore holds 260,096 tokens instead of 302,080 tokens, both
  with at most 256 running requests (`--max-num-seqs 256`). The sweep
  before this change (commit `4b1e5712`) ran with at most 128 running
  requests and a KV cache of 303,104 tokens. At concurrency 96, forward
  passes that mix
  decode and prefill rows took 30.5 to 30.9 ms instead of 31.4 to 31.9 ms.
  A prefill chunk at 32k tokens of context took 1.4 ms less. Forward passes of
  1,024 decode tokens got about 0.8 ms longer. Output throughput rose from
  8,264 tok/s to 8,319 tok/s at concurrency 64. It rose from 9,182 tok/s to
  9,366 tok/s at concurrency 96. It fell from 9,535 tok/s to 9,509 tok/s at
  concurrency 128. Paired
  per question, ARC-Challenge accuracy changed by +0.26 ± 0.29 percentage
  points, and accuracy on the first 2,000 MMLU-Pro questions changed by
  -0.95 ± 1.23 percentage points. `TPU_HY4_SP_LATENT_MOE=0` keeps the
  memory for the KV cache.
- **Engram rows by reduce-scatter.** Each chip reads the rows of its 2 hash
  heads for every token, and it needs all 16 heads' rows for its own
  tokens. An XLA all-gather and a relayout copy did that. Each chip now
  puts its rows in its own columns of a zero block, and one reduce-scatter
  leaves every chip its tokens' rows of all heads. Adding zeros is exact.
  The four all-gathers took 89 µs per forward pass and are gone. The first
  Engram layer's tiles also skip a relayout of 77 µs.
- **Selection words keep their layout.** The IndexPool's selection words
  passed a conditional as a view with another layout, so every sparse layer
  copied them back for its attention call. The copy took 33 µs per sparse
  layer at concurrency 96. A Pallas copy inside the conditional keeps the
  layout that the attention kernel reads. Forward passes that mix decode and
  prefill rows took 0.3 to 0.4 ms less, with the same outputs.

### The drafter's and the verifier's token math

- **Int8 LM head for drafts.** Each draft token needs a pass over the chip's
  vocabulary shard (92.8 MB in bf16). The shard is quantized once to int8
  with a scale per row, and the hidden rows are split into two int8 parts.
  The whole int8 shard then fits in VMEM, and one pass falls from 61.5 µs
  to 17.8 µs. Drafts change slightly, and the target still verifies them
  with its bf16 head. On Spec-Bench with 5 draft tokens per step, the
  drafter still averaged 2.89 to 2.90 tokens per step.
- **Verification from the vocabulary shards.** The drafts are single tokens,
  so the verifier needs only the draft's probability and one sample from the
  rest. Each chip computes five numbers per row from its shard, and only
  those numbers are gathered. The full logits (`[rows, 120,832]`) no longer
  cross the chips. At concurrency 32 the sampled verify fell from 0.87 ms
  to 0.17 ms per step. For greedy requests the same idea raised the output
  throughput at concurrency 96 from 6,936 to 7,563 tok/s.
- **Two-stage verify attention.** A verify window has 8 query rows, too few
  to keep the matrix or vector units busy. The kernel computes one KV
  block's scores while the previous block's softmax update runs. Output
  throughput at concurrency 96 rose from 7,563 to 7,767 tok/s.

### Long contexts

- **Verify windows in shared row blocks.** The selection kernel works on
  blocks of query rows. It gave every verify window its own block of 128
  rows. A window had 6 rows at the time: one token and 5 drafts. Eight
  windows now share a block of 64 rows. For 64 windows at 8k tokens of
  context, the selection fell from 1,847 µs to 283 µs per sparse layer
  (Figure 11).
- **Early exit in the radix select.** The top-511 select stops once every
  row's selection is fixed, which real scores reach a few bits below the
  exponent. For one window at 32k tokens of context, the select fell from
  59.4 µs to 33.3 µs.
- **The prefill selection split between chips.** Every chip selected the
  groups of all 1,024 tokens of a prefill chunk, so each row was scored
  eight times. At 25k to 32k tokens of context, the selection took 5.9 to
  7.0 ms of a prefill chunk of 43 to 46 ms. In a split-stream step, each
  chip now selects only the prefill rows of its own two ring blocks, and
  one ring all-gather joins the chips' rows. The selection fell to 2.0 to
  2.3 ms and the prefill chunk fell to 38.9 to 41.3 ms. TTFT for 32k input
  tokens fell from 1,294 ms to 1,213 ms at concurrency 1 and from 2,097 ms
  to 1,866 ms at concurrency 4. The outputs are the same.
- **Prefix caching and host KV offload.** IndexPool's state is per KV page,
  and cache hits end on page boundaries. The prefix cache therefore needed
  no new state. The host offload moves IndexPool's caches with their KV blocks.
  Section 1 has the results.

![Eight verify windows in eight blocks of 128 rows and in one block of 64 rows](../assets/hy4_flash/report/verify_row_blocks.png)

*Figure 11. Query rows of the selection kernel for 8 verify windows of 6
rows each (one token and 5 drafts). Each bar is one block of query rows,
drawn to scale. A colored band is one window's 6 rows. Left: every window
has its own block of 128 rows. Right: the 8 windows share one block of 64
rows.*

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
| An empty call | 4.7 µs of TensorCore wait | Moving work of less than about 5 µs saves no time |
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

The kernel runs on `plsc.ScalarSubcoreMesh`. The tables are pinned to host
memory. The model starts the kernel with an `optimization_barrier` on the
input of an earlier layer, so that XLA can't move the call to the step's
start.

![Timeline of a prefill chunk with and without the SparseCore copies](../assets/hy4_flash/report/engram_overlap.gif)

*Figure 12. Timeline of one 1,024-token prefill chunk, with the x axis in
µs. Top: the TensorCore issues the copies of the Engram rows. Bottom: the
SparseCore's scalar subcores issue them. The copies take the same time on
either processor. On the scalar subcores they run during the two decoder
layers before the Engram layer. The counter gives the time in µs in which
the TensorCore isn't computing. The numbers are from the build of Dec 20
that first included this change.*

**Four details decide the gain:**

![TensorCore time on Engram reads for five variants](../assets/hy4_flash/report/engram_wait.png)

*Figure 13. TensorCore time in µs on Engram reads in one 1,024-token prefill
chunk, for the five variants built on Dec 20. The gray label on the right
of each bar gives the time in ms of the chunk's forward pass.*

1. **No cost estimate on the call.** With the scheduler flag, XLA reads a
   call's cost estimate as the time the call takes. With an estimate of the
   bytes at HBM's bandwidth (about 10 µs), XLA made the TensorCore wait for
   the call right after the next kernel, long before the copies had ended.
   The TensorCore waited 902 µs per chunk. Without an estimate, XLA puts
   the wait where the rows are used, and the wait fell to 600 µs.
2. **Start each read two layers ahead.** SparseCore calls run one at a time.
   Four calls issued at the step's start ran back to back, and three of them
   still made the TensorCore wait about 200 µs each. Each read now starts
   two layers before its Engram layer. Two layers took about 1.6 ms at 1,024
   tokens on that build, five times the 296 µs of copies. The first Engram
   layer has only one decoder layer before it (detail 4).
3. **Only for chunks of 256 tokens or more.** A decode step of 64 tokens
   copies its rows in about 20 µs per Engram layer. Moving them would save
   less than the SparseCore costs: 8 to 14 µs at the program's start and
   about 5 µs for each of the four calls. Decode programs hold no
   SparseCore call and copy with the TensorCore.
4. **The first read in two halves.** The first Engram layer sits between
   decoder layers 0 and 1. Layer 0 later got SparseCore calls of its own
   (uses 2 and 3), and SparseCore calls run one at a time. As one call
   after layer 0's attention, the first read made the TensorCore wait
   156 µs. The read now comes in two halves, one per hash head of the chip.
   The first half (148 µs) starts when layer 0's selection call has ended,
   and the TensorCore waits 106 µs for it. The second half (149 µs) starts
   after layer 0's attention output. It runs behind the mix, an all-gather,
   layer 0's dense MLP and a reduce-scatter, and the TensorCore waits 6 µs
   for it.

**Gain.** The forward pass of a 1,024-token prefill chunk fell 3.0 %, from
33.09 ms to 32.10 ms. TTFT fell 2.2 to 6.9 % on the 1k / 1k workload at
concurrency 1 to 64 and on the 8k / 1k workload at concurrency 1 to 32.
TPOT didn't change. The
scores of MMLU-Pro, ARC-Challenge and U-MATH stayed in their run-to-run
range, as the same bytes are copied.

In the final build, the reads of a full 1,024-token step at concurrency 96
copy for 1,185 µs on the scalar subcores, about 296 µs per Engram layer
(Section 8). The TensorCore waits 112 µs for the first layer's rows and
nothing measurable for the other three layers. That hides 91 % of the copy
time.

### Use 2: a share of the IndexPool selection

**Problem.** A sparse layer scores every visible group of a token's context
and keeps the best 511. The TensorCore finds the 511th score with counting
passes over the row. At 32k tokens of context, the selection for one
1,024-token prefill chunk took 897 µs per sparse layer.

**Kernel.** A vector subcore selects with a byte histogram. It scatters
each key's byte into 256 buckets. It reads the bucket of the 511th key from
the running counts. It stops once every key with the found prefix is kept.
All
32 subcores of a chip need about 1.3 times the TensorCore's time for the
same rows, so moving the whole selection would be slower.

**Split.** The work is split by blocks of rows. The TensorCore first scores
10/16 of the blocks and writes their sort keys. The SparseCores select those
rows while the TensorCore scores and selects the rest. A merge joins the
mask words. The words are bit-identical to the TensorCore-only path.

![The IndexPool selection on the TensorCore alone and split with the SparseCores](../assets/hy4_flash/report/indexpool_selection_split.png)

*Figure 14. The selection of one sparse layer for a 1,024-token prefill
chunk at 32k tokens of context. Top: the 16 blocks of query rows. The
SparseCores select the 10 orange blocks and the TensorCore selects the 6
blue blocks. Bottom: the time in µs on the TensorCore alone, and with the
split. The orange bar runs on the SparseCores while the TensorCore works on
its own 6 blocks. The total lengths, 897 µs and 566 µs, are measured. The
lengths of the parts inside the split bars are schematic.*

| Context (tokens) | Selection per sparse layer, TensorCore only | Selection per sparse layer, 10/16 of the blocks on the SparseCores | Change |
| :--- | ---: | ---: | ---: |
| 8k | 341 µs | 278 µs | -18 % |
| 16k | 526 µs | 374 µs | -29 % |
| 32k | 897 µs | 566 µs | -37 % |

A share of 11/16 of the blocks makes the SparseCores the slower side. The
split runs in steps of 256 tokens or more. TTFT fell 1.7 to 4.3 % for
inputs of 8k tokens and more. In the final build, the 12 selection calls of
a full 1,024-token step at concurrency 96 take 161 µs on the vector
subcores, and the TensorCore waits 0.7 µs for all of them (Section 8).

**A second split, between chips.** Since Dec 25 the chips also divide a
long prefill's rows among themselves (Section 4). In such a step each
chip's TensorCore selects only its own eighth of the prefill rows, and the
SparseCores keep the verify windows' blocks. A 1,024-token prefill chunk at
25k to 32k tokens of context spends 2.0 to 2.3 ms on selection in its 12
sparse layers. With the TensorCore and SparseCore split alone it spent 5.9
to 7.0 ms.

### Use 3: KV compaction for sparse-attention verify windows

**Problem.** The sparse attention kernel streams every 512-token KV block
that a query covers and masks the groups IndexPool didn't select. Each query
of a verify window selects at most 2,048 tokens, and the selections of the
window's queries together are about 8 blocks' worth of tokens. They are
scattered over the whole context. At 32k tokens of context, a window
therefore reads 64 KV blocks to use 8 of them. The call grows with the
context. The next figures are from the build of Dec 21 (5 draft tokens per
step), for the attention call of 8 verify windows. The call took 16.6 µs
per layer at 1k tokens of context, 106.6 µs per layer at 8k tokens and
about 418 µs per layer at 32k tokens. A step runs 17 such
layers: 12 in the target and 5 in the drafter. The times in this
subsection are from that build.

![Streaming all 64 KV blocks against attending 8 compact blocks](../assets/hy4_flash/report/dsa_compaction.gif)

*Figure 15. KV compaction for the verify window of one request at 32k
tokens of context. The positions of the selected groups are schematic. The
block counts are measured. The times are in µs per sparse layer for a step
of 8 such requests. Top: the attention streams all 64 KV blocks. Bottom:
the attention reads 8 compact blocks.*

**Kernel.** For each request, the vector subcores scan the union of the
window's selection bits into a list of groups and copy those groups into
compact pages with the caches' layout. The window's own groups come last and
in order, so every query keeps its causal position. Each query's selection
becomes mask words over the compact groups, and the TensorCore attends over
the compact pages with the same attention kernel. The copy moves 16 groups
per indexed gather, with two gathers in flight, at about 1 TB/s of reads
plus writes.

**Pipelining.** With two runs, the SparseCores copy the second half of the
windows while the TensorCore attends the first half. For 8 verify windows
at 32k tokens of context, one run takes 140.4 µs per layer and two runs
take 134.0 µs per layer.

**Gate.** A fitted cost model picks, per step and layer, no compaction, one
run or two. Compaction also stays out of the smallest compiled programs,
where it can't save time. A program that contains the call has the
SparseCore's start cost in every step.

| Verify windows in the step, context in tokens | Attention per layer over the caches | Attention per layer over compact pages | Change per layer |
| :--- | ---: | ---: | ---: |
| 1 window, 32k tokens | 56.6 µs | 61.8 µs | +5 µs |
| 4 windows, 32k tokens | 211.3 µs | 106.2 µs | -105 µs |
| 8 windows, 16k tokens | 213.1 µs | 142.8 µs | -70 µs |
| 8 windows, 32k tokens | 417.9 µs | 134.0 µs | -284 µs |
| 32 windows, 8k tokens | 423.9 µs | 343.6 µs | -80 µs |

At first only programs of 32 tokens or more could compact. A server at
concurrency 1 or 2 runs the 16-token program, so its requests streamed
every KV block of their context. A later change lets the 16-token program
compact too, on servers without the draft tree of Section 6. In a
profile at concurrency 1 with a cached context of 70,000 tokens, the device
time of a decode step fell from 9.0 ms to 7.1 ms. The draft tree and
compaction don't work together in the 16-token program: the outputs were
wrong at 16k tokens of context. A server with the draft tree therefore
keeps compaction to programs of 32 tokens or more. At load it refuses the
setting that lets the 16-token program compact.
A server for long contexts gains from running without the draft tree,
which turns off above 4,096 tokens of context anyway. The final sweep ran
with the draft tree on. Its rows at concurrency 1 and 2 for inputs of 8k
to 32k tokens are therefore without compaction.

### Use 4, optional: a token memory for the drafter

Each request can keep its prompt and output in a device history. A
SparseCore kernel finds the latest earlier occurrence of the request's last
2 to 8 tokens and returns the tokens that followed it, as extra drafts. The
search takes 4 to 8 µs on one vector subcore. It starts while the TensorCore
runs the drafter's layers, and the TensorCore waits 0.1 µs for the result.

![The token memory finds the request's last tokens in its history and returns what followed](../assets/hy4_flash/report/drafter_token_memory.png)

*Figure 16. The drafter's token memory. Top: one request's history, with
example tokens. The kernel searches the history for the request's last
tokens (yellow) and finds their latest earlier occurrence. The tokens that
followed it (green) come back as extra drafts (hatched). Bottom: the search
runs on one vector subcore of a SparseCore while the TensorCore runs the
drafter's layers. The x axis is time and isn't to scale.*

The memory helps where the output repeats the prompt. On the build of
Dec 22, TPOT on HumanEval prompts at concurrency 1 fell 24 to 25 % with
the memory, against 12 % for seven draft tokens alone. On prompts whose
output doesn't repeat the prompt, the memory raises TPOT by 1 to 2 %, so
the default configuration leaves it off.

### Gain and cost of each SparseCore use

![Latency change of each SparseCore setting by input length and concurrency](../assets/hy4_flash/report/sparsecore_ablation.png)

*Figure 17. Change of the median inter-token latency in percent when one
SparseCore setting is turned on alone. Each row is one setting. Each column
is one input length in tokens and one concurrency in requests. Negative is
faster. Each cell prints the change in percent. A blue cell is faster and a
red cell is slower. The build is the one each setting was added in (5 draft
tokens per step, random prompts, greedy). The inter-token latency is the
time of one step, because each streamed chunk is one step. At concurrency 1,
a change within ±3 % is inside the noise between server starts (Section 7).
The Engram reads have no row, because they were measured on the earlier
build (Figure 13).*

| SparseCore use | Runs when | Gain where it helps | Cost where it doesn't |
| :--- | :--- | :--- | :--- |
| Engram reads | Steps of 256 tokens or more | Prefill chunk -3.0 %; TTFT -2.2 to -6.9 % | None: decode programs don't contain the call |
| Selection share | Steps of 256 tokens or more | Selection time per sparse layer -18 to -37 % at 8k to 32k tokens of context; TTFT -1.7 to -4.3 % | +68 µs per 1,024-token step at 1k tokens of context |
| KV compaction | Programs of 32 tokens or more (16 tokens without the draft tree), when the cost model picks it | Inter-token latency -11.7 % at concurrency 8 with 16k input tokens and -6.7 % at concurrency 8 with 32k input tokens. At concurrency 1 with 70k tokens of context, the decode step fell from 9.0 ms to 7.1 ms | About 22 µs of start and end cost per program. Inter-token latency +1.1 to +3.2 % at concurrency 1 with 1k to 16k input tokens, which is why the 16-token program first went without it |
| Second compaction run | When the cost model picks it | Inter-token latency -4.2 % at concurrency 8 with 16k input tokens | The second call costs about 13 µs |
| Token memory | Off by default | TPOT -24 to -25 % on HumanEval prompts at concurrency 1 | TPOT +1 to +2 % on text that doesn't repeat the prompt |

The build of Dec 21 added the selection share and the compaction, together
with the int8 head and the row-block changes of Section 4. End to end at
concurrency 1, its median inter-token latency fell 2.6 % with 1k input
tokens, 5.3 % with 8k input tokens, 8.1 % with 16k input tokens and 11.8 %
with 32k input tokens. At concurrency 8 it fell 15.4 % with 8k input
tokens, 30.0 % with 16k input tokens and 14.8 % with 32k input tokens.

### Scheduling lessons

- **SparseCore calls collide.** Adding the compaction gate to the sparse
  layers broke the Engram overlap: XLA finishes any SparseCore call in
  flight before a conditional that holds SparseCore calls. Three of four
  Engram reads ended early, and every prefill step lost 0.84 ms. Each read
  was moved to start right after the sparse layer's attention inside its
  window, which cut the loss to 0.13 ms.
- **Decide per program.** A runtime condition isn't enough, because the
  program has the start cost either way. Each SparseCore use has a minimum
  token count for the programs that may contain it.
- **Keep constants out.** An operand that XLA folds to a constant fails the
  SparseCore lowering. All operands are runtime arrays pinned to HBM, which
  also stops XLA from staging them through VMEM (17 µs per call).
- **Small gathers queue.** XLA offloads its own small gathers to the
  SparseCores, where they wait behind a long custom call. A select and a sum
  on the TensorCore replaced them.

## 6. Speculative decoding: changes to the algorithm

### DFly2, the checkpoint's drafter

The checkpoint's DFly drafter is five decoder layers that share the target's
embedding and LM head. The model card calls it DFly2.

![DFly2 architecture: each draft layer reuses the KV cache and the selected positions of one sparse attention layer of the target](../assets/hy4_flash/report/dfly2.png)

*Figure 18. The drafter in the checkpoint, from the
[Hy4-flash-FP8 model card](https://huggingface.co/tencent/Hy4-flash-FP8)
(Tencent, Tencent Hy License, unchanged; a copy of the license is next to
the image file). Left: the target model, which the drafter doesn't change.
Each draft layer (Transformer Block) reads the KV cache of one of the
target's sparse layers (DSA layers) and the positions that layer's indexer
selected (blue cells). Bottom: the drafter's input is the last accepted
token `t5`, fused with the target's last-layer hidden state, then mask
tokens. Top: the hidden correction turns the states `z6` to `z8` into the
drafts `t6` to `t8`, each with the token before it. The figure draws three
draft layers and three mask tokens. The checkpoint has five of each.*

One step works like this. Both forward passes are compiled programs on the
8 chips. The next step's target forward pass starts before the host has
seen this step's result.

- **Verify.** The target runs one forward pass over each request's last sampled
  token and its five drafts. The rejection sampler keeps the drafts before
  the first one it rejects, plus one token of the target's own. A step
  therefore yields 1 to 6 tokens.
- **Draft.** The drafter runs one forward pass over a six-token block per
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

Against decoding without speculation, this drafter gave 1.5 to 1.9 times
the output throughput on natural prompts (Spec-Bench). On random prompts at
concurrency 1 it gave up to 2.7 times the output throughput.

### Acceptance by draft position and the cost of a verified draft

Two measurements set the direction:

- **Acceptance falls with the draft's position.** These shares are for the
  checkpoint's drafter with 5 draft tokens per step. On code prompts, draft
  positions 1 to 5 were accepted in 85 %, 69 %, 56 %, 46 % and 37 % of the
  steps. On news summaries they were accepted in 67 %, 42 %, 28 %, 18 % and
  11 % of the steps. The later drafts are verified in every step and are
  mostly thrown away.
- **Verifying a draft costs time.** In profiles of the first DFly build at
  concurrency 1, a verify forward pass over six tokens takes 5.65 ms, against
  4.84 ms for a decode forward pass without speculation. Most of the difference
  is the MoE loading more experts. About 50 µs of the difference belongs to
  each draft, and the rest belongs to the window as a whole.

A longer window helps only where its extra drafts are accepted, and it hurts
everywhere else. So the changes add drafts, learn which drafts are worth
verifying, and make the drafts better.

![One speculative step with skipping and a draft tree](../assets/hy4_flash/report/dfly_step.gif)

*Figure 19. One decode step of one request with the changes below. The
tokens, the survival values and the threshold are examples. The survival of
a draft token is the estimated probability, from 0 to 1, that it and all
draft tokens before it are accepted. A draft token whose survival is below
the threshold is skipped. At concurrency 1 the real threshold is a
probability of about 0.015 on prose. In the animation, `last` is the last
accepted token and `d1` to `d7` are the 7 draft tokens.*

### Draft tokens per step: 5, 6 or 7

`num_speculative_tokens` can be up to 13 draft tokens per step. The drafter
appends more mask slots to its block and reads drafts from them. A step
with `K` draft tokens can restart up to `K` tokens back, so IndexPool's
ring of recent keys per page grew from 8 rows to 16 rows. The final
configuration uses 7 draft tokens per step.

From a concurrency of about 100, fewer draft tokens per step give more
output throughput. The server
batches 1,024 tokens per step, and a request with `K` draft tokens takes
`1 + K` of them. With fewer draft tokens, more requests fit in a step and
the prefill of arriving requests gets more of the step. TTFT then falls
and the interactivity of each request falls too. The table gives the
trade on the 1k / 1k workload with sonnet prompts, measured on Dec 25 and
26 with one server start per draft count. The rows for 7 and 5 draft
tokens are at commit `5dee8664`, and the rows for 6 draft tokens are at
commit `170c3bff`.

| Draft tokens per step, hidden correction | Concurrency (requests) | TTFT (ms) | Interactivity (tok/s per user) | Output throughput (tok/s) | Tokens per step |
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

Seven draft tokens give the highest output throughput up to concurrency
64. Six draft tokens give the highest output throughput at concurrency 96
(9,605 tok/s). Five draft tokens give the highest at concurrency 128
(10,060 tok/s). With five draft tokens, 104 requests run at a time at
concurrency 128, against 87 requests with seven draft tokens. A second
server start with six draft tokens gave 9,612 tok/s at concurrency 96 and
9,965 tok/s at concurrency 128.

Switching the draft count by load on one server gave no gain. vLLM's
batch-size schedule gives the 1,024-token program one draft count. We
tested a schedule of 7 draft tokens per step up to 64 running requests and
5 draft tokens per step above that. It gave 7,178 tok/s at concurrency 64,
8,705 tok/s at concurrency 96 and 9,622 tok/s at concurrency 128. Each
figure is below the best fixed
draft count at that concurrency.

### Survival estimate from acceptance counts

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

### Skipping drafts with low survival

A draft whose survival is below a threshold becomes a skipped token:

- Every request still has a window of the same length, so no program
  recompiles when the number of live drafts changes.
- The MoE routes a skipped token to no expert, and the MoE kernel copies
  only the experts that live tokens use. A skipped draft saves about 50 µs
  of a step, most of what verifying it costs.
- The rejection sampler counts a skipped token as rejected, so skipping
  can't change the output.

### Skip threshold from the step's load

A draft stays when its expected gain is more than the tokens its verify time
would give at the step's own rate:

```text
keep draft k  if  s_k >= 50 µs * T / (5,800 µs + 800 µs * B)

B = requests in the step
T = expected tokens of the step = sum over requests of (1 + s_1 + ... + s_K)
```

The three constants were measured on this server on Dec 22: 50 µs per
verified draft token, 5,800 µs for a step and 800 µs more per request in
the step. The threshold is a survival probability between 0 and 1. It is
about 0.015 at concurrency 1 on prose. It rises with the number of requests
in the step and with their acceptance. For eight requests that write code
and keep 5.1 tokens per step each, it is about 0.17 (50 µs x 41 tokens /
12,200 µs). With seven draft tokens per step the threshold can't pass 0.26,
its value when 8 requests accept every draft token (50 µs x 64 tokens /
12,200 µs). A step with more
than 64 verify rows keeps every draft. The MoE kernel then gathers each
expert's tokens into tiles, and one more draft adds almost no MoE work.
That rule raised the output throughput by 2.7 to 4 % at concurrency 16 to
96.

### Hidden correction retrained for 7 draft tokens

The checkpoint's drafter was trained for five draft tokens. A window of 7
draft tokens reads two slots that it never trained on. We retrained only
the hidden correction (47M parameters) on the drafter's own slot states:

1. Serve the configuration with 7 draft tokens and a dump setting, and send
   it 15,369 prompts that no measurement uses. In 40 minutes that gave 2.3M
   rows of slot states and the tokens that the target accepted.
2. Train one epoch on one chip.
3. Serve with the new tensors in place of the checkpoint's tensors.

The gain was first computed offline, on dumped requests that the training
didn't use. There the accepted draft tokens per step rose from 1.65 to
1.86, which is 2.65 to 2.86 tokens per step. A fifth of the training data
gave less than half of that gain. The retrained correction was then served
on 13 prompt sets outside the training data. Tokens per step changed by
-0.7 to +8.1 %, and TPOT at concurrency 1 changed by -6.7 to +1.0 %. The
drafter's layers, the embedding and the LM head are unchanged.

### Draft tree at concurrency 1

At concurrency 1, the 16-token program has 8 unused rows. The step uses
them to verify a branch next to the chain of draft tokens. The drafts of
the step then form a tree. This is tree-based speculative decoding:
[EAGLE-2](https://arxiv.org/abs/2406.16858) and
[SGLang](https://docs.sglang.io/docs/advanced_features/speculative_decoding)
call the structure a draft tree, and
[SpecInfer](https://arxiv.org/abs/2305.09781) calls it a token tree. The
tree here has one branch:

- **Where it branches.** The branch leaves the chain at the depth `j` with
  the highest `p_1 * ... * p_(j-1) * q_j`. Here `p_i` is the drafter's
  probability for its draft at depth `i`, and `q_j` is the probability of
  its runner-up at depth `j`. This is the chance that the chain is right up
  to `j` and the runner-up takes over there.
- **What the branch holds.** The runner-up and the drafter's greedy
  continuation of it, drafted as one extra row in the drafter's passes.
  Branch drafts with survival below 0.05 are skipped.
- **How it is verified.** The target verifies the branch as a second request
  in rows 8 to 15 of the same program. The branch needs its own copy of the
  request's newest KV page, so its block table points at a scratch page that
  a kernel fills inside the forward pass. When the branch accepts more
  tokens, its rows replace the chain's, and the next forward pass copies the
  page back.
- **Exactness.** The chain and the branch are both scored against the
  target's greedy tokens, so the output is the same as without the branch.

The draft tree was measured on the build of Dec 23 at concurrency 1, on
short prompt sets. It added 5.0 to 12.4 % tokens per step, and TPOT changed
by -5.8 to +0.5 % (HumanEval is the one prompt set that got slower). A step
with the branch took 0.5 to 0.6 ms longer at short contexts. The extra time
has four parts:

- about 270 µs of MoE time for the tokens of the branch
- 160 µs of window attention for the branch's window
- 127 µs in the drafter
- the rest in collectives and copies

The extra time grows with the context and reaches 1.03 ms at 32k
tokens of context, so the branch turns off above 4,096 tokens of context.
At concurrency 8 the branch raised TPOT by 1.2 to 2.4 %, so the draft tree
is a setting for concurrency 1.

### Tokens per step and TPOT gained by each change

![Acceptance by draft position for five tasks](../assets/hy4_flash/report/acceptance_by_position.png)

*Figure 20. Share of decode steps that accept the draft token at each draft
position, at concurrency 1. The x axis is the position of the draft token
in the step (1 is the first draft token). The y axis is the share of steps
in percent. Each panel is one task: Python code instructions, MMLU-Pro
answers with reasons, XSum summaries, json-mode-eval and creative writing.
Orange squares are the checkpoint's DFly with 5 draft tokens per step. Blue
circles are the final drafter configuration with 7 draft tokens per step.
Both are measured at commit `e3af5ecc`.*

![Median TPOT per task at concurrency 1, checkpoint drafter and final drafter](../assets/hy4_flash/report/tasks_tpot_c1.png)

*Figure 21. Median TPOT in ms at concurrency 1 for seven tasks, at commit
`e3af5ecc`. Orange squares are the checkpoint's drafter and blue circles
are the final drafter configuration. The label of each row gives the final
drafter's interactivity in tok/s per user, the change of TPOT in percent
(paired per request) and the tokens per step. No tuning or training used
the Python code, XSum, WMT16 and MMLU-Pro prompts.*

| Change | Effect of the change alone, across the task prompt sets | Change to greedy outputs |
| :--- | :--- | :--- |
| 7 draft tokens per step with draft skipping, against 5 draft tokens per step | TPOT -12 to +1 % at concurrency 1 and -11 to -1 % at concurrency 8; never slower beyond run noise | None (greedy outputs equal on every prompt) |
| Retrained correction | Tokens per step -0.7 to +8.1 %; TPOT -6.7 to +1.0 % at concurrency 1 | None |
| Draft tree | Tokens per step +5.0 to +12.4 %; TPOT -5.8 to +0.5 % at concurrency 1 | None (1,127 of 1,127 held-out outputs equal) |
| All of them, against the checkpoint's DFly | Tokens per step +15 to +31 %; TPOT -3.7 to -16.3 % at concurrency 1 and -1.5 to -12.4 % at concurrency 8 | None (280 of 280 outputs equal) |

Tokens per step rose by about the same factor in each quarter of a request.
On code prompts, paired per request, the factors for the four quarters are
1.30, 1.34, 1.33 and 1.30. The gain therefore doesn't depend on how far the
request has run.

Appendix C lists the methods that were measured and not used.

## 7. Results and evaluation

### Method

- **Hardware.** One `ct6e-standard-8t` VM with 8 v6e chips. Attention is
  tensor-parallel across the 8 chips and the experts are expert-parallel
  across them. The KV cache is FP8.
- **Server.** `vllm serve` with at most 1,024 batched tokens per step. The
  final configuration has these settings:
  - 7 draft tokens per step with draft skipping
  - the retrained correction
  - the draft tree up to 4,096 tokens of context
  - greedy tokens from the vocabulary shards
  - split iHC streams with MoE rows in the latent width
  - the co-activation expert placement
- **Load.** `vllm bench serve` in closed loop: concurrency N keeps N
  requests in flight. A run sends 4 requests per concurrency slot and at
  least 16 requests. Every request generates 1,024 output tokens with
  `--ignore-eos` and greedy decoding. The sonnet prompts are slices of
  vLLM's `sonnet.txt`. Every request of the final sweep completed.
- **Metrics.** TTFT and TPOT are medians over the requests of a run.
  Interactivity is 1,000 / median TPOT in ms. Output throughput counts the
  output tokens of all requests over the run's duration.
- **Noise.** Two server starts of the same build differ by up to 3 % in
  output throughput, at concurrency 1 and at high concurrency alike.

### Accuracy

All evaluations use `reasoning_effort=no_think`. Every score is an accuracy
in percent, from the latest run of that benchmark.

| Benchmark | Questions | Accuracy (%) | Build of the latest run | Model card, Base model (%) |
| :--- | ---: | ---: | :--- | ---: |
| MMLU-Pro, 5-shot chain-of-thought prompt (micro / macro average) | 12,032 | 83.1 / 82.6 | `04ac55fd` | 71.1 (one figure on the card) |
| ARC-Challenge | 1,172 | 97.0 | `5dee8664` | 95.0 |
| U-MATH, text problems, judged by the served model | 900 | 80.6 | `04ac55fd` | 69.8 |

Four changes after commit `04ac55fd` alter the numerics. Each was checked
on ARC-Challenge and on the first 2,000 MMLU-Pro questions, with the change
on against the change off. Appendix J has those checks and the scores of
the earlier builds.

The model card reports these benchmarks for the Base model, so the instruct
checkpoint scoring higher is expected. A broken build scores far below.
Every build also passes a 13-prompt smoke test that includes recalling a
passphrase from 8k tokens back.

### Interactivity by task

Figure 21 gives the TPOT and the interactivity at concurrency 1 for seven
tasks, measured at commit `e3af5ecc`. The tokens per step decide the
interactivity. JSON output averages 5.9 tokens per step and reaches 943
tok/s per user. Creative writing (no_robots Generation) averages 2.3 tokens
per step
and reaches 319 tok/s per user. At concurrency 8, TPOT with the final
drafter configuration is 1.5 to 12.4 % lower than with the checkpoint's
DFly on the four held-out tasks.

Natural chat prompts average fewer tokens per step than the sonnet text:

| Prompts | Concurrency (requests) | Interactivity (tok/s per user) | Output throughput (tok/s) | Tokens per step |
| :--- | ---: | ---: | ---: | ---: |
| Spec-Bench, 13 categories, up to 512 output tokens | 1 | 488 | 462 | 3.29 |
| Spec-Bench, 13 categories, up to 512 output tokens | 32 | 137 | 3,932 | 2.95 |
| Math reasoning with thinking on, up to 4,096 output tokens | 1 | 601 | 554 | 4.07 |
| Math reasoning with thinking on, up to 4,096 output tokens | 8 | 282 | 1,528 | 3.61 |

The answers of the thinking run have very different lengths, and the last
long answer runs alone. The output throughput at concurrency 8 depends on
that tail. It was 1,528 tok/s in the final sweep and 1,922 tok/s on Dec 24,
with an interactivity of 282 and 281 tok/s per user.

### Against API providers

OpenRouter publishes each provider's median output throughput per request
over its last 30 minutes of traffic. For the three fastest providers it
also charts that median over one week and prints the average. These rows
were read at 01:04 UTC on 2026-12-27:

| Provider | Share of OpenRouter's requests for the model (%) | Median output throughput per request, last 30 minutes (tok/s) | Average of that median over one week (tok/s) | Price per million input tokens / per million output tokens |
| :--- | ---: | ---: | ---: | ---: |
| Fireworks Spot | 97.3 | 119 | 111 | $0.035 / $0.1405 |
| Fireworks | 0.6 | 117 | 110 | $0.07 / $0.281 |
| Featherless | 1.5 | 95 | not shown | $0.039 / $0.1435 |
| DeepInfra | 0.3 | 87 | 94 | $0.07 / $0.281 |
| Pearl Research | 0.4 | 62 | not shown | $0.05 / $0.20 |

The fastest provider's median is 119 tok/s. At every concurrency of the
1k / 1k sweep, up to concurrency 256 (137 tok/s per user), the v6e server's
interactivity is above it. The two sides aren't measured the same way. The
providers' figures come from live traffic with each user's prompts and
sampling, measured by OpenRouter. Our figures come from one benchmark
measured on the VM.

## 8. Profile analysis

### How the profiles are made

The server's phased profiler captures 8 steps of each kind (decode only,
prefill heavy, balanced) on every chip. The captures are profile files in
the xplane format. We read them with `xprof`'s trace-viewer conversion. It
gives one event per device operation with its start and duration. The
events cover the TensorCore's ops, each SparseCore's ops and the compiled
programs around them. The scripts in
`scripts/hy4_flash/report/` turn those events into the two figures below.

### A full 1,024-token step at concurrency 96

![Device time of one forward pass by kernel family for four builds](../assets/hy4_flash/report/step_breakdown_c96.png)

*Figure 22. Device time in ms of one target forward pass of a 1,024-token
step at concurrency 96, on one chip (rank 0), by kernel family. The four
bars are
the build before the split streams (`32d15cb5`, Dec 24), the build with the
split streams (`4b1e5712`, Dec 24), the build with routing before the
all-gather (`c9146ac9`, Dec 25) and the final build (`b2890a2e`, Dec 26).
Each bar gives the median of the 7 full steps of its capture. The table
below is the last bar. In the last bar the attention projections include the
reduce-scatter of the gated output, which the other bars count as a
collective.*

| Kernel family | Device time per forward pass (ms) | Share of the forward pass | Time per layer, and the family's earlier time |
| :--- | ---: | ---: | :--- |
| MoE experts | 12.5 | 41 % | 305 µs per MoE layer. Reading 453 MB of expert weights at 1,638 GBps takes 277 µs, so the kernel runs at 91 % of the memory bound |
| Attention projections | 5.0 | 16 % | The gated output with its reduce-scatter takes 80 µs in a window layer and 66 µs in a sparse layer, which is 3.2 ms per forward pass. The prologue takes 31 µs per layer and the KV write takes 13 µs per layer |
| Collectives | 4.5 | 15 % | Per layer, 35 µs for the all-gather before attention, 22 µs for the all-gather of latent rows before the experts and 43 µs for the reduce-scatter after the experts, which waits for the slowest chip. The family took 7.6 ms on Dec 25 |
| Window attention | 3.2 | 10 % | 105 µs per window layer for the verify windows and the prefill rows in one call. The family took 4.4 ms on Dec 25, in two calls per layer |
| Sparse attention and IndexPool | 2.6 | 9 % | Per sparse layer, 132 µs for the verify windows and 28 µs for the IndexPool update. The update took 68 µs per sparse layer on Dec 25 |
| Router and dense MLPs | 1.3 | 4 % | The family took 2.6 ms before routing moved ahead of the all-gather and 1.8 ms after it. The projection to the latent width now runs on each chip's own rows |
| iHC mix | 0.5 | 2 % | The family took 2.9 ms before the streams were split |
| Other | 0.9 | 3 % | Includes 0.11 ms of waiting for the first Engram rows and 0.09 ms in which the TensorCore runs nothing |

The forward pass took 34.46 ms in the profile of Dec 25 (the third bar) and
takes 30.53 ms now. The changes of Dec 25 and 26 therefore cut it by 3.9 ms, or
11 %. The drafter's program adds 2.12 ms per step. Its largest parts are
0.68 ms of sparse attention and 0.69 ms of collectives.

The TensorCore is busy for 99.7 % of the forward pass. What is left to gain is
inside the kernels and between the chips:

- **MoE load across chips.** Per MoE layer, the slowest chip's kernel runs
  for 330 µs and the average chip's kernel for 308 µs. The reduce-scatter
  that follows waits for the slowest chip, so each layer loses 22 µs. Over
  41 MoE layers that is about 0.9 ms of a step. The loss was 28 µs per
  layer on Dec 25, before the co-activation placement. What remains differs
  from step to step.
- **Weight prefetches during the gated output.** In the model, the gated
  output with its reduce-scatter takes 80 µs of device time for a window
  layer's 8 heads. In a microbenchmark of a chain of 8 layers it takes
  57 µs of device time. It takes 75 µs once XLA copies the next kernel's
  weights into VMEM while it runs. Reading those weights without the
  prefetch was slower overall (appendix D).
- **Verify attention.** The 80 to 87 verify windows of 8 rows each are many
  small matmuls. The two-stage kernel overlaps them, and the rest is
  per-block overhead.
- **MoE weights.** The kernel is at the memory bound. Only fewer bytes would
  help, and the v6e has no 4-bit matmul.

### What the device does, microsecond by microsecond

![Device trace of one forward pass: whole run and first 1.5 ms](../assets/hy4_flash/report/device_trace_c96.png)

*Figure 23. One target forward pass of a 1,024-token step at concurrency
96, as the device ran it (the step of median length). The x axis is the
time since the start of the forward pass, in ms in the top panel and in µs
in the bottom panel. Top: all 30.5 ms of the forward pass colored by kernel
family, with the colors of the legend. The 41 blue blocks are the MoE
layers. Bottom: the first 1.5 ms (1,500 µs), with one row for the
TensorCore, one row for the SparseCores' scalar subcores and one row for
their vector subcores. The hatched block is the TensorCore waiting. The
gray blocks in the scalar row are the Engram row copies. The amber marks in
the vector row are the IndexPool selection calls.*

Reading the bottom panel from the left:

1. **Embedding and its all-reduce** (27 and 128 µs). The token rows come
   from the chips' vocabulary shards.
2. **Layer 0, a sparse layer.** An all-gather brings the mixed rows (34 µs).
   The prologue (26 µs), the IndexPool update (28 µs) and the selection
   follow.
3. **The selection split.** The TensorCore writes the sort keys of 10/16 of
   the row blocks. Both SparseCores select those blocks in 9 µs (the two
   amber marks at 316 µs). In that time the TensorCore selects the other
   blocks and writes the step's keys into the KV cache. The TensorCore
   doesn't wait.
4. **The first half of the Engram read.** The first Engram layer sits
   between decoder layers 0 and 1. The rows of the chip's first hash head
   start to copy 420 µs after the start of the forward pass, when the
   selection call has ended. The copy takes 148 µs. The
   TensorCore runs the attention's decode and prefill rows (34 µs) and then
   waits 106 µs (hatched): the copy must end before the verify attention.
5. **Sparse attention** over the verify windows (132 µs), then the gated
   output with its reduce-scatter in one kernel (68 µs).
6. **The second half of the Engram read** starts 769 µs after the start of
   the forward pass and takes 149 µs.
   In that time the TensorCore runs the mix, an all-gather, layer 0's dense
   MLP and a reduce-scatter, and then it waits 6 µs. The other three Engram
   layers have two whole decoder layers before them, and their reads are
   fully hidden.
7. **Layer 1** repeats the pattern, with its selection call on the
   SparseCores at 1,083 µs. Its MoE layer follows: the router at 1,365 µs
   (7 µs), the all-gather of latent rows (22 µs) and the experts from
   1,400 µs (332 µs).

### A decode step at concurrency 1

In a profile of the final build at concurrency 1 with 1k tokens of context,
a decode step takes 7.09 ms for the target forward pass and 0.76 ms for the
drafter. The step has seven draft tokens and the draft tree, so the target
verifies two windows of 8 rows each:

| Part of the target forward pass | Device time (ms) | Note |
| :--- | ---: | :--- |
| MoE experts | 2.39 | 41 layers of 58 µs on average: each copies the experts that the rows of both windows route to |
| MoE up-projection, shared expert and all-reduce in one kernel | 1.14 | 28 µs per layer on average |
| Attention output and all-reduce in one kernel | 0.61 | 14.6 µs per layer on average |
| Attention prologue | 0.27 | 6.4 µs per layer on average |
| Window and sparse attention with the KV write, IndexPool | 0.72 | One attention call per layer: 15 µs in a window layer, 11 µs in a sparse layer; the IndexPool kernels take 11 µs per sparse layer |
| Router and dense matmuls | 0.59 | |
| iHC mix | 0.17 | 2.0 µs per call |
| Waits for weight copies, other, idle | 1.20 | 0.89 ms where the TensorCore runs nothing |

The benchmark's mean step is shorter than the profiled step. The benchmark
gives 7.2 ms per step (5.30 tokens per step at a mean TPOT of 1.36 ms), and
the profile gives 7.85 ms (7.09 ms + 0.76 ms). Part of the 0.89 ms of idle
time is therefore the profiler's own cost. At concurrency 1 the step is
bound by weight reads too. Each live row routes to 16 experts, and the MoE
kernel copies the 7.1 MB of every routed expert once per layer.

## 9. Profit analysis

### Assumptions

- **Revenue.** Every measured token is sold at OpenRouter's price for
  `tencent/hy4-flash`. The list price is $0.07 per million input tokens and
  $0.281 per million output tokens (DeepInfra and Fireworks). Input tokens
  that the provider reads from its cache cost $0.003 per million at the
  list price. The lowest price is $0.035 per million input tokens and
  $0.1405 per million output tokens (Fireworks Spot).
- **Cost.** Only the TPU VM is counted, at Google Cloud's list price for
  v6e in us-east1. The VM has 8 chips. One chip-hour costs:
  - $2.70 on demand
  - $1.89 on a 1-year commitment
  - $1.35 with Dynamic Workload Scheduler (DWS) Flex-start
  - $1.22 on a 3-year commitment
  - $0.573957 on Spot
- **Load.** The 1k / 1k sweep with sonnet prompts. Each request has one
  input token per output token, so one million output tokens earn $0.351
  together with their input tokens. The server runs at the given
  concurrency for the whole hour.
- **Service level.** On the 1k / 1k workload, interactivity is above
  110 tok/s per user at every concurrency from 16 to 256.
- **Rounding.** Revenue is computed from the unrounded token rates and the
  unrounded Spot price ($4.5917 per hour), so a cell can differ by a cent,
  or a break-even rate by 2 tok/s, from what the rounded columns give.

### Margin on the 1k / 1k workload by server price

![Revenue per server-hour against server cost by price basis](../assets/hy4_flash/report/profit.png)

*Figure 24. Revenue in USD per server-hour at each concurrency on the
1k / 1k workload, against the server's cost in USD per hour on each price
basis (dashed lines). The three solid lines are revenue with DFly at the
list price, revenue with DFly at the lowest OpenRouter price, and revenue
without speculative decoding at the list price. The numbers on the blue
line give the interactivity in tok/s per user at that concurrency.*

The margin is the revenue minus the server cost, in USD per server-hour.
Appendix I gives the revenue and the margin on each price basis at every
concurrency from 16 to 256. The answer by price basis, at the list token
price:

| Server price basis | Server cost per hour | Output throughput to break even (tok/s) | Lowest profitable concurrency in the sweep |
| :--- | ---: | ---: | :--- |
| Spot | $4.59 | 3,634 | Concurrency 32: margin +$2.06 per hour, interactivity 209 tok/s per user |
| 3-year commitment | $9.76 | 7,724 | Concurrency 64: margin +$0.64 per hour, interactivity 156 tok/s per user, TTFT 0.17 s |
| DWS Flex-start | $10.80 | 8,547 | Concurrency 96: margin +$0.95 per hour, TTFT 1.5 s |
| 1-year commitment | $15.12 | 11,966 | None: list token prices would have to rise 1.22 times |
| On demand | $21.60 | 17,094 | None: list token prices would have to rise 1.74 times |

- **The 3-year commitment.** At concurrency 96 the margin of $1.99 per hour
  is 20 % of the server cost. The server must run at that concurrency 83 %
  of the time to break even. At concurrency 256 it must do so 78 % of the
  time. On Dec 24 the margin at concurrency 96 was $0.81 per hour, or 8 %
  of the server cost.
- **Fewer draft tokens earn more at high concurrency.** With five draft
  tokens per step, the server reaches 10,060 output tok/s at concurrency
  128 (Section 6). That is $12.71 of revenue per hour and a margin of
  +$2.95 per hour on the 3-year commitment, at an interactivity of 117
  tok/s per user. Six draft tokens give $12.62 of revenue per hour and a
  margin of +$2.86 per hour at concurrency 128, at 130 tok/s per user.
- **Speculative decoding decides the result.** Without the drafter, the
  server of Dec 24 earned at most $6.27 per hour (4,960 output tok/s at
  concurrency 256). That is below the server
  cost on every price basis except Spot.
- **Cost per million tokens.** At concurrency 96 the server processes 66.9
  million tokens per hour (input plus output). On the 3-year commitment
  that costs $0.146 per million tokens, against a blended revenue of
  $0.1755 per million tokens.
- **The lowest provider price.** At the lowest price on OpenRouter, revenue
  peaks at $6.22 per hour at concurrency 256. Only the Spot price is below
  that revenue, from concurrency 64.
- **Value of throughput.** At concurrency 256, each percent of output
  throughput is worth $0.12 of revenue per hour.

### Margin on chat prompts and long inputs

The table gives the margin of the chat and long-input workloads on the
final build, at the list token price. Every input token bills as new input.
The chat rows at concurrency 96 and above send the 480 Spec-Bench prompts
three times (1,440 requests).

| Workload | Draft tokens per step | Lowest concurrency that covers the Spot cost | Highest revenue (USD per server-hour) | Margin there on Spot (USD per hour) | Margin there on a 3-year commitment (USD per hour) |
| :--- | ---: | :--- | :--- | ---: | ---: |
| Chat prompts (Spec-Bench, up to 512 output tokens) | 5 | not run below concurrency 96 | $10.93 at concurrency 192 | +$6.33 | +$1.17 |
| Chat prompts (Spec-Bench, up to 512 output tokens) | 6 | not run below concurrency 96 | $10.24 at concurrency 192 | +$5.65 | +$0.48 |
| Chat prompts (Spec-Bench, up to 512 output tokens) | 7 | 32: 137 tok/s per user, TTFT 0.07 s | $9.57 at concurrency 192 | +$4.98 | -$0.19 |
| 8k / 1k, sonnet prompts | 7 | 16: 162 tok/s per user, TTFT 0.49 s | $8.12 at concurrency 96 | +$3.53 | -$1.64 |
| 16k / 1k, sonnet prompts | 7 | 8: 200 tok/s per user, TTFT 0.86 s | $7.41 at concurrency 128 | +$2.82 | -$2.35 |
| 32k / 1k, sonnet prompts | 7 | 2: 428 tok/s per user, TTFT 1.2 s | $7.21 at concurrency 64 | +$2.62 | -$2.55 |

- **Chat prompts cover the 3-year cost with five draft tokens per step.**
  Chat prompts average 2.8 to 2.9 tokens per step, against 4.6 to 4.7 on
  sonnet text, so the 8 rows of a request with seven draft tokens earn
  less. With five draft tokens a request takes 6 rows, and 170 requests fit
  in a step in place of 128. At concurrency 128 the server gives 8,859
  output tok/s, which is $10.60 per hour. That is $0.84 above the 3-year
  cost and $6.00 above the Spot cost, at 80 tok/s per user and a TTFT of
  0.27 s. At concurrency 192 the margin on the 3-year commitment is $1.17
  per hour, the revenue also covers DWS Flex-start by $0.13 per hour, and
  the TTFT is 2.7 s. With seven draft tokens the highest revenue is $0.19
  per hour below the 3-year cost.
- **Long inputs cover the Spot cost.** A step holds 1,024 tokens, and a
  prefill token earns $0.07 per million where an output token earns $0.281
  per million. The highest revenue of the three long-input workloads is
  $7.21 to $8.12 per hour, which is 17 to 26 % below the 3-year cost.
- **Idle hours and other costs.** Disks, network egress and operations
  aren't counted.

### Margin on multi-turn agent sessions on a Spot server

A coding agent sends its whole history again on every turn. Providers bill
the part they read from a cache at $0.003 per million tokens, which is 4 %
of the price of new input tokens. This subsection pairs the list token
price with the cost of a Spot server, $4.59 per hour for the 8 chips.

- **Workload.** The replay plays the Claude Code sessions of Section 1 with
  64 sessions in flight. A session sends its next turn as soon as the reply
  arrives. Each session starts at a turn between 25 % and 75 % of its
  length, so the server sees a session that already runs. The KV entries of
  its earlier turns are in a 400 GB store in the server's host memory (the
  host store) before the replay starts, so the first turn prefills only its
  new input. Each later prompt carries the server's own earlier replies. A
  turn has 82,271 input tokens and 852 output tokens on average.
- **Server.** The build is commit `b55019d0` of Dec 28 with 7 draft tokens
  per step. Its KV cache in HBM holds 3,016,301 tokens, against 260,096
  tokens in the final configuration of Dec 26. Four changes give that room.
  The window layers keep only their last 512 tokens. The sparse layers' KV
  cache is split over the 8 chips. IndexPool stores its keys as 8-bit
  floats. The server uses 96 % of the HBM
  (`--gpu-memory-utilization 0.96`). KV entries that leave the HBM go to
  the host store. Here a step batches up to 2,048 tokens, against 1,024
  tokens in the final configuration.
- **Billing.** A token bills as cached input when the server reads its KV
  entries from the HBM cache or from the host store. It bills as new input
  when the server computes it.
- **Measurement.** A replay runs for 750 s. The result counts the turns
  that finish between 300 s and 700 s, as the mean of two replays. The
  first 300 s are left out because the 64 sessions have just entered. The
  window ends at 700 s because from about 730 s the host store has dropped
  histories of sessions that haven't started yet. From 200 s on, the turns
  of every 50 s have a mean input of 78,000 to 87,000 tokens. No request
  failed.

![Revenue by token class against the Spot server cost, and revenue over the replay](../assets/hy4_flash/report/agent_profit.png)

*Figure 25. Revenue of the agent-session replay at the list token price,
in USD per server-hour, with 64 sessions in flight. Left: the gray bar is
the cost of the 8-chip server on Spot. The stacked bar is the revenue, the
mean of the two replays over 300 s to 700 s, split into output tokens
(blue), new input tokens (orange) and cached input tokens (green). The
arrow is the margin. Right: the revenue of each replay over time. Each
marker is the revenue of the turns that finish in 50 s, the dashed line is
the Spot server cost, and the gray band is the window of the result. The
first marker is low because few turns finish in the first 50 s.*

| Token class | Tokens per turn | Throughput (tok/s) | List price (USD per million tokens) | Revenue (USD per server-hour) | Share of revenue |
| :--- | ---: | ---: | ---: | ---: | ---: |
| New input | 2,995 | 11,047 | $0.07 | $2.78 | 30.5 % |
| Cached input | 79,276 | 292,426 | $0.003 | $3.16 | 34.6 % |
| Output | 852 | 3,141 | $0.281 | $3.18 | 34.8 % |
| All tokens | 83,123 | 306,614 | | $9.12 | 100 % |

- **The margin on Spot is $4.53 per hour.** The revenue of $9.12 per hour
  is 1.99 times the Spot server cost of $4.59 per hour. The server must
  carry this load 50 % of the time to break even. Appendix K gives each
  replay.
- **Each token class earns about one third of the revenue.** The server
  finishes 3.69 turns per second. Of a turn's input tokens, 96.4 % are
  cache hits. They earn $3.16 per hour at 4 % of the price of new input.
- **Service level.** The median TTFT is 3.1 s. The median TPOT is 17.1 ms,
  which is an interactivity of 58 tok/s per user. A request gains 4.77
  tokens per step.
- **Cost per million tokens.** The server processes 1,104 million tokens
  per hour (input plus output). On Spot that costs $0.0042 per million
  tokens, against a blended revenue of $0.0083 per million tokens.
- **Replies are computed again.** A cache hit ends at the last full
  1,024-token block of the previous prompt. The server computes the
  previous reply and the rest of that block again, and those tokens bill
  as new input. They are 35 % of the new input tokens. At the cached price
  they would lower the revenue to $8.19 per hour and the margin to $3.60
  per hour.
- **A replay of 1,800 s earns less.** When the host store is full, it
  drops the entries used least recently. In a replay of 1,800 s it dropped
  the histories of 147 of the 382 sessions before they started. Each of
  those first turns prefilled its whole history. The revenue over 60 s to
  1,740 s was $8.47 per hour, which is $3.88 per hour above the Spot cost.
- **Spot preemption.** A preemption stops the server and empties the HBM
  cache and the host store. The cost of filling them again isn't counted.
- **Against the final configuration of Dec 26.** That server ran the replay
  from empty caches with 8 sessions in flight. Its KV cache in HBM held
  about three sessions, and the median TTFT was 8.3 s. It earned $2.48 per
  hour, which is $2.12 per hour below the Spot cost.

## Appendix

### A. Full concurrency sweep

Final configuration at commit `b2890a2e`, one server start on 2026-12-26,
sonnet prompts, greedy, 1,024 output tokens, `--max-num-seqs 256`. All
requests completed.

| ISL / OSL (tokens) | Concurrency (requests) | TTFT (ms) | TPOT (ms) | Interactivity (tok/s per user) | Total throughput, input + output (tok/s) | Output throughput (tok/s) | Output throughput per chip (tok/s) | Tokens per step |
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

The model README has the sweep of 2026-12-24 at commit `4b1e5712`. That
sweep gave an output throughput of 8,366 tok/s at concurrency 96 on the
1k / 1k workload. A second server start of that build gave 8,686 tok/s at
concurrency 256.

### B. Baseline build against the Pallas build

Both builds ran random prompts on 2026-12-19, with one server start each.
The Pallas build is commit `a88219a5`. The baseline build is commit
`7fd6ddda` with the Engram fix for async scheduling. A second run of the
Pallas build gave an output throughput of 126 tok/s at concurrency 1, and
Section 2 uses that run. The last three columns give the Pallas build
relative to the baseline build, computed from the unrounded values.

| ISL / OSL (tokens) | Concurrency (requests) | Baseline build, output throughput (tok/s) | Pallas build, output throughput (tok/s) | Output throughput, Pallas / baseline | TTFT, baseline / Pallas | TPOT, baseline / Pallas |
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
| Thirteen draft tokens per step with the SparseCore token memory | Wins only where the output repeats the prompt (TPOT -24 % on HumanEval prompts at concurrency 1). On other prompts it gives at most 6 % more tokens per step, while a step at concurrency 8 takes about 12 % longer |
| A draft count per compiled program (13 draft tokens per step at concurrency 1, 7 draft tokens per step from concurrency 2) | TPOT 1.4 to 1.5 % higher on fresh prompts and on Spec-Bench with the retrained correction |
| Thirteen draft tokens per step with a correction retrained for them | TPOT 3.5 % higher (paired per request) than with seven draft tokens |
| A per-request memory written after each verify and read before the LM head (trained on 13,625 requests) | Validation cross-entropy loss 2.2005 against 2.1693 without it (lower is better) |
| A nearest-neighbor memory of the request's corrected slot states | Accepted draft tokens per step within 0.02 of the drafter's |
| The hidden correction fine-tuned per task | -0.3 to +1.6 % accepted draft tokens per step |
| A memory of other requests' texts | 0.97 to 1.04 times the tokens per step of the request's own memory |
| A draft count chosen each step from the recent tokens per step | An oracle choice of the draft count gains at most 2 % over the adaptive threshold |
| Reading all drafts in a few batched passes | On code prompts, acceptance at draft positions 4 to 7 fell and TPOT rose 10 to 32 % |
| SparseCore KV compaction inside the draft tree's 16-token programs | Wrong outputs at 16k tokens of context; the server refuses the combination at load |
| The correction retrained again with four more task types (2.4M training rows in all) | 2.2 % more accepted draft tokens per step offline, all of it on the new task types. Served, it tied the first retrained correction: output throughput 9,342 tok/s against 9,110 tok/s at concurrency 96 and 9,614 tok/s against 9,507 tok/s at concurrency 128, inside the spread between server starts |
| A draft count that follows the load (vLLM's batch-size schedule: 7 draft tokens up to 64 running requests, 5 draft tokens above) | Output throughput 7,178 tok/s at concurrency 64, 8,705 tok/s at concurrency 96 and 9,622 tok/s at concurrency 128, each below the best fixed draft count (Section 6) |

### D. Serving and kernel ideas that were measured and not used

| Idea | Result |
| :--- | :--- |
| Steps of 2,048 tokens with DFly (build of Dec 24) | Output throughput 6,174 tok/s at concurrency 64, 6,763 tok/s at concurrency 128 and 6,842 tok/s at concurrency 256. On the same build, steps of 1,024 tokens gave 6,626 tok/s at concurrency 64, 7,095 tok/s at concurrency 128 and 7,326 tok/s at concurrency 256 |
| Steps of 768 tokens (build of Dec 24) | Prefill starves: output throughput 6,366 tok/s at concurrency 64 |
| Verify KV blocks of 256 or 1,024 tokens | The fixed cost per block dominates |
| Decode kernels with a smaller VMEM request | TPOT 48 % higher at concurrency 1: XLA then moves more weights into VMEM with blocking copies |
| FP8 weights converted in VMEM for the dense linear layers | Bit-exact, but the conversion doesn't overlap the matmul and cancels the halved bytes |
| XLA's reduce-scatter for the split streams | 68 µs for a tensor of 1,024 rows x 3,072 values, as slow as a full all-reduce (66 µs). The Pallas ring phase takes 35 µs |
| The KV write inside the attention call at 1,024 tokens | 33.87 against 33.78 ms per forward pass; it stays for steps of up to 256 tokens |
| The fused gated output with one ring step's rows (128) per block | No faster than the kernel followed by the ring: the matrix units run shorter blocks slower |
| The all-gather fused into the kernel that reads its rows (64-row blocks) | 122 µs against 72 µs for the two kernels |
| The MoE's shared expert and up projection inside the reduce-scatter after the experts | 59.1 µs against 56.8 µs for the separate kernels at 1,024 tokens. Fusing a producer into the ring saves time only when its compute takes longer than the ring |
| The gate and output weights stored `[in, out]` for the gated output | Bit-exact. It was 17 µs faster per call in a loop that reused one layer's weights. With each layer's own weights it tied. In serving the call got slower (87 to 90 µs against 80 to 82 µs) |
| The shared expert's weights read from HBM by its kernel, where XLA prefetches them into VMEM | The gated output before it fell from 75 µs to 64 µs. The shared expert rose from 7.3 µs to 21.5 µs. A chain of 8 layers got slower (7.22 ms against 6.71 ms) |
| An in-place merge of the SparseCores' selection words | 8.1 µs against 11 µs per sparse layer, and no shorter forward pass (30.29 against 30.20 ms) |
| Selector matmuls in the MoE kernel in place of its lane selects | Bit-exact; 7 µs slower per MoE layer at concurrency 96 |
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
| Model facts, GPU throughput claim | [Hy4-flash-FP8 model card](https://huggingface.co/tencent/Hy4-flash-FP8), "Model Introduction" and "Optimization Approach" | "220B total parameters (including 64B Engram parameters) with just 12B active parameters per token"; "pushes decoding speed past **150 tokens/s**" |
| Engram on GPU servers | [vLLM recipe](https://recipes.vllm.ai/tencent/Hy4-flash), "Prerequisites" | "Engram tables are offloaded to host RAM by default" |
| Provider output throughput and prices | OpenRouter providers page for `tencent/hy4-flash`, "Providers" table and "Performance" section, read at 01:04 UTC on 2026-12-27 | "Throughput is how fast the model writes (tokens per second — higher is better)."; "Throughput 119tok/s P50, best across providers"; "Fireworks Spot \| 97.3% \| $0.035 \| $0.1405 \| $0.0015 \| 0.41s \| 119 tok/s"; "1 week Throughput Fireworks Spot Avg 111 tok/s Fireworks Avg 110 tok/s DeepInfra Avg 94 tok/s" |

### F. Reproducing the measurements

`scripts/hy4_flash/` holds the scripts behind every number, and its README
maps each result to its script. From that directory, after
`./prepare_data.sh`. `HY4_MODE` selects the server settings in
`serve_hy4.sh`. `HY4_MODE=chat` is the final configuration of the
concurrency sweep and of the chat revenue. `HY4_MODE=agent` is the server
of the agent-session replay. `K` sets the draft tokens per step.

```bash
# The sweep of Sections 1 and 9 with its profile of a full step: 1k inputs,
# then the long inputs on the same server.
C="1 2 4 8 16 32 64 96 128"
HY4_MODE=chat CONCS="$C 192 256" SPEC_CONCS="1 32" PROFILE_CONC=96 \
  AFTER="L1= L8='$C' L16='$C' L32='$C' LS= bash bench_sweep.sh RPT" \
  dfx/sonnet_points.sh RPT
python3 sweep_tables.py RPT               # its table and plot points
python3 cost_model.py bench_hy4/sweep_RPT 1024 chat   # revenue and margins
HY4_MODE=chat K=6 CONCS="64 96 128" dfx/sonnet_points.sh K6R   # six drafts
# Section 9: chat prompts at high concurrency with 5, 6 and 7 drafts.
for K in 5 6 7; do
  HY4_MODE=chat K=$K CONCS= SPEC_CONCS="96 128 192 256" SPEC_PROMPTS=1440 \
    dfx/sonnet_points.sh CK$K
  python3 cost_model.py bench_hy4/sweep_CK$K specbench
done
# Section 9: the agent-session replay, 64 sessions in flight for 750 s. Run
# it twice (FPQ96a, FPQ96b); collect.py reads the turns of 300 s to 700 s.
HY4_MODE=agent dfx/offload_drive.sh FPQ96a
HY4_MODE=agent dfx/offload_drive.sh FPQ96b
python report/collect.py KIT EVALS report/measured.json agent_sessions
dfx/agentic_drive.sh                      # the Claude Code session replay
dfx/qk_drive.sh; dfx/qf2_drive.sh         # DFly start and final on standard tasks
```

`dfx/pareto_drive.sh` made the sweep of Dec 24. The profile at
concurrency 1 comes from a request sent while the server's phased profiler
runs
(`/start_profile` and `/stop_profile`).

The figures of this report:

```bash
python report/collect.py KIT EVALS report/measured.json   # needs xprof
python report/figures.py ../../docs/assets/hy4_flash/report
python report/diagrams.py ../../docs/assets/hy4_flash/report   # Sections 4, 5
python report/animations.py ../../docs/assets/hy4_flash/report
python plot_pareto.py bench_hy4/pareto_RPT.csv \
  ../../docs/assets/hy4_flash/report/sonnet_pareto "TITLE" "upper right" \
  "NOTE ON THE LEFT ENDS"                                    # Figure 2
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

### G. Claude Code session replay: the points of Figure 3

The replay ran on the builds of Dec 24 with a context limit of 131,072
tokens. Concurrency N means N sessions in flight.

| Prefix caching | Concurrency (sessions) | TTFT (ms) | Interactivity (tok/s per user) | Total throughput, input + output (tok/s) | Output throughput (tok/s) | Input tokens read from a cache (%) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| off | 1 | 5,498 | 380 | 11,143 | 86 | 0 % |
| off | 8 | 40,670 | 65 | 12,499 | 113 | 0 % |
| on | 1 | 214 | 362 | 28,110 | 313 | 90.6 % |
| on | 2 | 234 | 251 | 35,247 | 408 | 90.6 % |
| on, host offload | 1 | 204 | 432 | 31,851 | 357 | 90.5 % |
| on, host offload | 4 | 1,223 | 242 | 50,655 | 597 | 90.2 % |
| on, host offload | 8 | 7,946 | 239 | 49,172 | 598 | 89.1 % |
| on, host offload | 32 | 40,390 | 225 | 43,766 | 492 | 84.5 % |

### H. Build timeline: the points of Figure 4

All rows use the 1k / 1k workload.

| Measured (UTC) | Commit | What changed | Concurrency 1: output throughput (tok/s) | Concurrency 1: median TPOT (ms) | Concurrency 64: output throughput (tok/s) | Concurrency 96: output throughput (tok/s) |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: |
| Dec 18 code, measured again on Dec 19 03:11 with a fix for its Engram input | `7fd6ddda` | Baseline build: XLA ops, vLLM TPU's generic sparse-attention kernel, SparseCore gathers | 72 | 13.74 | 1,387 | not run |
| Dec 19 02:37 | `4568fafc` | Attention, IndexPool and iHC as Pallas kernels; FP8 dense linear layers loaded as bf16; small per-layer tensors stacked into one buffer per name | 112 | 8.93 | 2,374 | not run |
| Dec 19 13:46 | `12f8b958` | Routing kernel and the dense-expert MoE kernel | 120 | 8.27 | 2,653 | not run |
| Dec 19 22:25 | `a88219a5` | Every block as a Pallas kernel; Pallas all-reduces | 126 | 7.88 | 2,763 | not run |
| Dec 20 02:43 | `4a5a9ab0` | Engram hash on the device; rows by DMA from pinned host memory | 195 | 5.07 | 3,407 | not run |
| Dec 20 08:07 | `ca056d4a` | Expert placement; all-reduce inside the producer kernels; shift-based index math | 220 | 4.49 | 3,664 | not run |
| Dec 20 12:23 | `fb3a7a39` | Engram prefill reads on the SparseCores (TTFT -2 to -7 %) | 221 | 4.49 | 3,689 | not run |
| Dec 20 20:49 | `939699f0` | DFly drafter with 5 draft tokens per step (random prompts, temperature 0.9) | 587 | 1.58 | 6,199 | not run |
| Dec 21 11:03 | `04ac55fd` | SparseCore selection and KV compaction, int8 drafter head, verification from the vocabulary shards (Section 5 has the gains) | 777 (random prompts, greedy) | 1.29 | not run | not run |
| Dec 23 19:47 | `2c9d643a` | 7 draft tokens per step, draft skipping, retrained correction of the drafter (sonnet prompts from this row on) | 638 | 1.36 | 6,514 | not run |
| Dec 24 19:40 | `32d15cb5` | Greedy tokens from the vocabulary shards; two-stage verify attention; every draft verified in steps of more than 64 verify rows | not run | not run | 7,172 | 7,935 |
| Dec 24 21:00 | `95f6eae3` | Split iHC streams | not run | not run | 7,547 | 8,278 |
| Dec 24 21:26 | `4b1e5712` | Sweep of Dec 24 | 581 | 1.63 | 7,707 | 8,366 |
| Dec 25 00:43 | `c9146ac9` | Routing before the all-gather | 588 | 1.59 | 7,789 | 8,370 |
| Dec 25 05:20 | `2187327d` | One attention call per layer; window keys in 64-key pieces; first Engram read in two parts | 667 | 1.37 | 8,121 | 8,654 |
| Dec 25 11:37 | `4d64b231` | The KV write in the attention call for small steps; the gated attention output and its reduce-scatter in one kernel | not run | not run | 7,875 | 8,764 |
| Dec 25 19:06 | `53eed0da` | Less vector work per attention block; eight IndexPool tiles per pass; prefill selection split between chips; Engram rows spread by a kernel | not run | not run | 8,310 | 9,198 |
| Dec 25 23:31 | `5dee8664` | Co-activation expert placement; MoE rows in the latent width | not run | not run | 8,319 | 9,366 |
| Dec 26 18:27 | `b2890a2e` | Selection words keep their layout; final sweep | 715 | 1.21 | 8,231 | 9,298 |

### I. Revenue and margin by concurrency: the points of Figure 24

The workload is 1k / 1k with sonnet prompts, at OpenRouter's list price.
The margin is the revenue minus the server cost on that price basis.

| Concurrency (requests) | Interactivity (tok/s per user) | Output throughput (tok/s) | Revenue at list price (USD per server-hour) | Margin on Spot (USD per server-hour) | Margin on a 3-year commitment (USD per server-hour) | Margin on Flex-start (USD per server-hour) | Margin on a 1-year commitment (USD per server-hour) | Margin on demand (USD per server-hour) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 16 | 261 | 3,549 | $4.49 | -$0.11 | -$5.27 | -$6.31 | -$10.63 | -$17.11 |
| 32 | 209 | 5,260 | $6.65 | +$2.06 | -$3.11 | -$4.15 | -$8.47 | -$14.95 |
| 64 | 156 | 8,231 | $10.40 | +$5.81 | +$0.64 | -$0.40 | -$4.72 | -$11.20 |
| 96 | 138 | 9,298 | $11.75 | +$7.16 | +$1.99 | +$0.95 | -$3.37 | -$9.85 |
| 128 | 138 | 9,600 | $12.13 | +$7.54 | +$2.37 | +$1.33 | -$2.99 | -$9.47 |
| 192 | 138 | 9,750 | $12.32 | +$7.73 | +$2.56 | +$1.52 | -$2.80 | -$9.28 |
| 256 | 137 | 9,843 | $12.44 | +$7.85 | +$2.68 | +$1.64 | -$2.68 | -$9.16 |

### J. Accuracy by build and by change

All evaluations use `reasoning_effort=no_think`. MMLU-Pro has 12,032
questions and uses a 5-shot chain-of-thought prompt. ARC-Challenge has
1,172 questions. U-MATH has 900 text problems, judged by the served model.
Every score is an accuracy in percent.

| Build | MMLU-Pro accuracy, micro / macro average (%) | ARC-Challenge accuracy (%) | U-MATH accuracy (%) |
| :--- | ---: | ---: | ---: |
| Baseline build | 82.9 / 82.4 | 96.8 | 80.3 |
| Pallas kernels (`a88219a5`) | 83.4 / 82.9 | 96.9 | 81.7 |
| With the DFly drafter (`939699f0`) | 83.1 / 82.7 | 96.8 | 80.3 |
| With the SparseCore work (`04ac55fd`) | 83.1 / 82.6 | 96.8 | 80.6 |
| DFly configuration of Dec 24 (`e3af5ecc`) | not run | 96.8 | not run |
| Model card, Base model | 71.1 (one figure on the card) | 95.0 | 69.8 |

Four later changes alter the numerics. Each was checked on ARC-Challenge
and on the first 2,000 MMLU-Pro questions, with the change on against the
change off. A paired difference is in percentage points with its 95 %
confidence interval.

| Change (commit) | Change in MMLU-Pro accuracy on the first 2,000 questions (percentage points, ± 95 % confidence interval) | ARC-Challenge accuracy with the change against without it (%) |
| :--- | ---: | ---: |
| Split iHC streams (`95f6eae3`) | +0.95 ± 1.23 | 96.93 against 96.93 |
| Window keys in 64-key pieces (`2187327d`) | 0.0 (76.7 % against 76.7 %; no interval computed) | 97.18 against 96.93 |
| Co-activation expert placement (`0b209ffa`) | 0.00 ± 1.28 | 96.76 against 96.93 (paired difference -0.17 ± 0.24 percentage points) |
| MoE rows in the latent width (`5dee8664`) | -0.95 ± 1.23 | 97.01 against 96.76 (paired difference +0.26 ± 0.29 percentage points) |

### K. Agent-session replay: the two replays of Figure 25

Both replays ran on commit `b55019d0` with 64 sessions in flight. Each row
counts the turns that finish between 300 s and 700 s. Revenue is at the
list token price, and the margin is against the Spot server cost of $4.59
per hour.

| Replay | Turns finished | Turns per second | New input (tok/s) | Cached input (tok/s) | Output (tok/s) | TTFT (ms) | Interactivity (tok/s per user) | Revenue (USD per server-hour) | Margin on Spot (USD per hour) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 1,467 | 3.67 | 11,100 | 291,384 | 3,116 | 3,091 | 58.4 | $9.10 | +$4.50 |
| 2 | 1,484 | 3.71 | 10,993 | 293,468 | 3,166 | 3,125 | 58.2 | $9.14 | +$4.55 |
| Mean | 1,476 | 3.69 | 11,047 | 292,426 | 3,141 | 3,108 | 58.3 | $9.12 | +$4.53 |
