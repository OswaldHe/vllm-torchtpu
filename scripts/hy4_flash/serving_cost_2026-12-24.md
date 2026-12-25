# Hy4-Flash on a TPU v6e-8: throughput and serving cost

Measured and priced on 2026-12-24, on one v6e-8 server (TP8 + EP). "DFly"
below is the final configuration of the model README at commit
`4b1e5712`: seven drafts, adaptive skipping, the retrained correction, the
second path for a single request, greedy tokens from the vocabulary shards
(`TPU_GREEDY_TOP_TOKENS=1`) and split iHC streams
(`TPU_HY4_SEQUENCE_PARALLEL=1`). The runs without speculation are from
commit `6f801f04`.

## Summary

- **Highest total output:** 8,686 tok/s at 256 concurrent requests, with
  DFly. At that point the median TTFT is 19.7 s and each user gets 122
  tok/s. The server runs about 85 requests at a time and queues the rest.
  At 96 requests it makes 8,366 tok/s with a 1.7 s TTFT and 123 tok/s per
  user. At 64 requests it makes 7,707 tok/s with a 195 ms TTFT and 149
  tok/s per user.
- **Without speculation,** the peak is 4,960 tok/s at 256 requests, with
  a 29.3 s TTFT and 33 tok/s per user. The KV cache limits it to 153
  running requests.
- **Speed against providers:** per user, the server is faster than every
  OpenRouter provider of Hy4-Flash up to 32 concurrent requests. It's
  faster than all of them except DeepInfra at every concurrency up to 256.
- **Profit:** at the list API price, a server on a 3-year commitment
  covers its chip cost for chat-like traffic from 96 concurrent requests:
  +$0.81 per server-hour at 96 and +$1.22 at 256, with each user at 122 to
  123 tok/s. On Spot it earns +$5.15 to +$6.38 from 64 requests. 1-year
  and on-demand capacity lose money at every concurrency. At the lowest
  OpenRouter price, only Spot pays. Agentic traffic loses money at every
  price basis, with or without the prefix cache.

## Throughput against concurrency

Sonnet 1k / 1k: `vllm bench serve` on slices of vLLM's `sonnet.txt`,
1,024 output tokens with `--ignore-eos`, greedy, 4 requests per slot (at
least 16). Per-user speed is 1,000 / median TPOT. The DFly rows up to 128
requests are the model README's concurrency sweep (`--max-num-seqs 128`).
The 192 and 256 rows come from a second server start with
`--max-num-seqs 256`. The run without speculation has no 96 point.

| Concurrency | DFly output tok/s | DFly median TTFT ms | DFly per-user tok/s | No speculation output tok/s | No speculation median TTFT ms | No speculation per-user tok/s |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 581 | 45 | 612 | 218 | 45 | 222 |
| 2 | 1,132 | 56 | 669 | 396 | 77 | 201 |
| 4 | 1,547 | 65 | 477 | 687 | 138 | 176 |
| 8 | 2,509 | 76 | 380 | 1,116 | 188 | 142 |
| 16 | 3,575 | 91 | 276 | 1,714 | 245 | 110 |
| 32 | 5,286 | 125 | 211 | 2,524 | 251 | 80 |
| 64 | 7,707 | 195 | 149 | 3,608 | 266 | 57 |
| 96 | 8,366 | 1,696 | 123 | - | - | - |
| 128 | 8,480 | 5,234 | 122 | 4,894 | 283 | 39 |
| 192 | 8,646 | 12,544 | 123 | 4,867 | 1,658 | 33 |
| 256 | 8,686 | 19,690 | 122 | 4,960 | 29,285 | 33 |

The two servers hit different limits:

- **DFly** runs 1,024-token steps, and each request takes 8 rows of a
  step. At 256 requests the server log shows 82 to 89 running, the rest
  waiting, and the KV cache 56 to 60 % full. Steps of 2,048 tokens were
  slower: 6,763 output tok/s at 128 requests against 7,095 with 1,024-token
  steps (commit `6900b2ea`, `--gpu-memory-utilization 0.85`; at the
  default HBM share the rejection sampler's precompile ran out of HBM).
- **No speculation** runs 2,048-token steps. At 256 requests the log
  shows 153 running, 103 waiting and the KV cache 99.7 % full. The KV
  cache holds 315,392 tokens, about 154 requests of 2,048 tokens.

## Speed against other providers

OpenRouter's providers page for `tencent/hy4-flash` publishes each
endpoint's median throughput and latency over its last 30 minutes of
traffic. These rows end at 02:39 UTC on 2026-12-24. Prices are per
million tokens. The page defines the two measures: "Throughput is how
fast the model writes (tokens per second — higher is better). Latency is
total round-trip time (lower is better)."

| Provider | Input | Output | Cache hit | Median throughput, tok/s | Median latency (round trip) | Requests |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| DeepInfra | $0.07 | $0.281 | $0.003 | 204 | 501 ms | 29,236 |
| Fireworks | $0.07 | $0.281 | $0.003 | 96.5 | 639 ms | 516 |
| Featherless | $0.039 | $0.1435 | $0.00205 | 93 | 1,258 ms | 2,531 |
| Fireworks Spot | $0.035 | $0.1405 | $0.0015 | 90 | 617 ms | 15,335 |
| Pearl Research | $0.04 | $0.16 | $0.0024 | 67 | 1,463 ms | 8,770 |
| Tencent | $0.07 | $0.281 | $0.003 | 49 | 3,280 ms | 154,592 |

Tencent Cloud's own table (updated 2026-12-21) lists Hy4-Flash at the
same $0.07, $0.281 and $0.003, and bills Hy4 at 50 % of list until
2026-12-31.

DFly's per-user speed is 276 to 669 tok/s up to 16 requests, 1.4 to 3.3
times DeepInfra's median. At 32 requests it's 211 tok/s, 1.03 times
DeepInfra. From 64 to 256 requests it's 122 to 149 tok/s, below DeepInfra
and above the other five providers.

## What a server costs

TPU v6e (Trillium) per chip-hour, from Google Cloud's TPU pricing page
(us-east1) and its Spot VMs pricing page:

| Price basis | Per chip-hour | Per v6e-8 hour |
| :--- | ---: | ---: |
| Spot | $0.573957 | $4.59 |
| 3-year commitment | $1.22 | $9.76 |
| DWS Flex-start | $1.35 | $10.80 |
| 1-year commitment or Calendar mode | $1.89 | $15.12 |
| On demand | $2.70 | $21.60 |

## Revenue and margin

Revenue per server-hour sells the measured tokens at the list price
($0.07 input, $0.281 output) and at the lowest one (Fireworks Spot,
$0.035 and $0.1405). The break-even chip-hour price is revenue / 8.
Compare it with the table above.

| Workload | Revenue per hour, list | Revenue per hour, lowest | Break-even per chip-hour, list | Break-even per chip-hour, lowest |
| :--- | ---: | ---: | ---: | ---: |
| Chat 1k / 1k, DFly, 256 requests (peak) | $10.98 | $5.49 | $1.37 | $0.69 |
| Chat 1k / 1k, DFly, 96 requests (123 tok/s per user) | $10.57 | $5.29 | $1.32 | $0.66 |
| Chat 1k / 1k, DFly, 64 requests (149 tok/s per user) | $9.74 | $4.87 | $1.22 | $0.61 |
| Chat 1k / 1k, DFly, 16 requests (276 tok/s per user) | $4.52 | $2.26 | $0.56 | $0.28 |
| Chat 1k / 1k, no speculation, 256 requests (peak) | $6.27 | $3.13 | $0.78 | $0.39 |
| Agentic, 8k / 1k, DFly, 128 requests (peak) | $3.64 | $1.82 | $0.46 | $0.23 |
| Claude Code replay, caching with host offload, 8 requests (peak) | $2.40 | $1.20 | $0.30 | $0.15 |

Margin per server-hour for chat at list prices:

| Price basis | 96 requests | 128 requests | 256 requests |
| :--- | ---: | ---: | ---: |
| Spot | +$5.98 | +$6.12 | +$6.38 |
| 3-year commitment | +$0.81 | +$0.96 | +$1.22 |
| DWS Flex-start | -$0.23 | -$0.08 | +$0.18 |
| 1-year commitment or Calendar mode | -$4.55 | -$4.40 | -$4.14 |
| On demand | -$11.03 | -$10.88 | -$10.62 |

At 256 requests, list prices would have to rise 1.38 times to cover a
1-year commitment and 1.97 times for on demand.

The agentic row bills input in Artificial Analysis's agentic mix: 7 cache
hits and 2 new input tokens for every output token. So 7 of every 9 input
tokens earn $0.003 per million. Its rows come from the README's sweep of
sonnet 8k / 1k, which has 8 input tokens per output token and runs with
prefix caching off, so the server prefills all 9. The KV cache holds about
33 such requests, and the rest wait. It needs 1.26 times the list price
to cover Spot.

The replay row bills the Claude Code sessions of the model README
(`dfx/agentic_replay.py`, commit `6900b2ea`). The prefix cache and the
host store served 89 % of the input tokens at the cache-hit price, and
the rest bill as new input. At 8 requests, caching gave 3.9 times the
total tok/s of the same replay without it (49,172 against 12,499), but
$2.40 of revenue per server-hour against $3.24: the cached tokens bill at
4 % of the new-input price. It needs 1.91 times the list price to cover
Spot.

## What would change the answer

- **A shorter step.** Every point from 96 requests up runs full
  1,024-token steps, so output tok/s follows the step time. At 96 requests
  a step takes 34.6 to 35.6 ms of forward and 2.1 ms of drafting. The MoE
  layers take 11.7 ms of it at the HBM roofline of their FP8 weights, and
  the reduce-scatter after each MoE layer waits about 30 µs for the rank
  with the most routes.
- **A price for speed.** Up to 16 requests, each user gets 1.4 to 3.3
  times DeepInfra's median speed. At 16 requests the revenue at list
  price falls 2 % short of Spot cost, and a 3-year commitment needs 2.16
  times list.

## Notes and limits

- All runs are greedy. Hy4's default temperature is 0.9, and sampling
  lowers DFly's acceptance; that wasn't measured here.
- Sonnet slices with `--ignore-eos` keep 4.4 to 5.1 tokens a step. Natural
  chat keeps less: Spec-Bench averaged 2.8 to 3.3 in the README's sweeps.
- OpenRouter's figures are live traffic with each user's prompts and
  sampling, measured from OpenRouter. The server's figures are one
  benchmark measured on the VM. Neither controls for the other's
  conditions.
- The Spot page's table didn't say which region it prices. Spot prices
  differ by region and can change daily.
- Costs count only the TPU VM at list price. They leave out disks,
  network egress, idle hours and operations. Revenue assumes the server
  runs full every hour.
- At concurrency 1 the split iHC streams change the text, and the drafter
  keeps fewer tokens a step on it: 625 against 646 output tok/s on 64
  sonnet prompts, slower on 36 of the 64 requests. The model README's
  sweep section gives the numbers.

## Reproduce

From `scripts/hy4_flash/` after `./prepare_data.sh`:

```bash
dfx/pareto_drive.sh                                    # DFly up to 128 requests
CONCS="192 256" ENV_EXTRA="TPU_HY4_DFLY_TREE=1 \
  TPU_HY4_DFLY_TREE_MAX_CONTEXT=4096 TPU_GREEDY_TOP_TOKENS=1 \
  TPU_HY4_SEQUENCE_PARALLEL=1" dfx/sonnet_points.sh PFS96  # 192 and 256
dfx/conc_drive.sh                                      # no speculation (sweep_CNS)
python3 cost_model.py bench_hy4/sweep_P128S 1024 chat    # DFly speed and margin
python3 cost_model.py bench_hy4/sweep_CNS 1024 chat      # no speculation
python3 cost_model.py bench_hy4/sweep_P128S 8192 agentic
python3 cost_model.py bench_hy4/agentic_OFF4 replay      # from dfx/agentic_replay.py
```

`cost_model.py` holds the prices above, with their sources.
