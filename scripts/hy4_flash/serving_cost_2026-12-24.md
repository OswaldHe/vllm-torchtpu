# Hy4-Flash on a TPU v6e-8: throughput and serving cost

Measured and priced on 2026-12-24, on one v6e-8 server (TP8 + EP) at
commit `6f801f04`. "DFly" below is the recommended configuration for two
or more requests: seven drafts, adaptive skipping and the retrained
correction.

## Summary

- **Highest total output:** 7,144 tok/s at 128 concurrent requests, with
  DFly. At that point the median TTFT is 6.2 s and each user gets 102
  tok/s. The server runs about 85 requests at a time and queues the rest.
  At 64 requests it makes 6,666 tok/s with a 220 ms TTFT and 129 tok/s per
  user.
- **Without speculation,** the peak is 4,960 tok/s at 256 requests, with
  a 29.3 s TTFT and 33 tok/s per user. The KV cache limits it to 153
  running requests.
- **Speed against providers:** per user, the server is faster than every
  OpenRouter provider of Hy4-Flash up to 16 concurrent requests. It's
  faster than all of them except DeepInfra at every concurrency up to 256.
- **Profit:** at the list API price, a server covers its chip cost only on
  Spot capacity, and only for chat-like traffic. Agentic traffic loses
  money at every price basis. The server has no prefix cache, and its KV
  cache holds only about 33 requests with 8k contexts.

## Throughput against concurrency

Sonnet 1k / 1k: `vllm bench serve` on slices of vLLM's `sonnet.txt`,
1,024 output tokens with `--ignore-eos`, greedy, 4 requests per slot (at
least 16). Per-user speed is 1,000 / median TPOT.

| Concurrency | DFly output tok/s | DFly median TTFT ms | DFly per-user tok/s | No speculation output tok/s | No speculation median TTFT ms | No speculation per-user tok/s |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 650 | 48 | 762 | 218 | 45 | 222 |
| 2 | 981 | 59 | 593 | 396 | 77 | 201 |
| 4 | 1,489 | 69 | 482 | 687 | 138 | 176 |
| 8 | 2,477 | 82 | 415 | 1,116 | 188 | 142 |
| 16 | 3,557 | 110 | 273 | 1,714 | 245 | 110 |
| 32 | 4,939 | 133 | 191 | 2,524 | 251 | 80 |
| 64 | 6,666 | 220 | 129 | 3,608 | 266 | 57 |
| 128 | 7,144 | 6,224 | 102 | 4,894 | 283 | 39 |
| 192 | 7,137 | 14,971 | 99 | 4,867 | 1,658 | 33 |
| 256 | 7,140 | 23,794 | 98 | 4,960 | 29,285 | 33 |

The two servers hit different limits:

- **DFly** runs 1,024-token steps, and each request takes 8 rows of a
  step. At 256 requests the server log shows 78 to 91 running, the rest
  waiting, and the KV cache 52 to 62 % full. With 2,048-token steps,
  the rejection sampler's precompile ran out of HBM. At the default HBM
  share it needed a 944 MB buffer with 854 MB free. At
  `--gpu-memory-utilization 0.88` it needed a 1.85 GB program
  reservation with 1.62 GB free.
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

DFly's per-user speed is 273 to 762 tok/s up to 16 requests, 1.3 to 3.7
times DeepInfra's median. At 32 requests it's 191 tok/s, below
DeepInfra. From 128 to 256 requests it's 98 to 102 tok/s, still above
the other five providers.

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
| Chat 1k / 1k, DFly, 128 requests (peak) | $9.03 | $4.51 | $1.13 | $0.56 |
| Chat 1k / 1k, DFly, 64 requests | $8.42 | $4.21 | $1.05 | $0.53 |
| Chat 1k / 1k, DFly, 16 requests (273 tok/s per user) | $4.49 | $2.25 | $0.56 | $0.28 |
| Chat 1k / 1k, no speculation, 256 requests (peak) | $6.27 | $3.13 | $0.78 | $0.39 |
| Agentic, 8k / 1k, DFly, 32 requests (peak) | $3.14 | $1.57 | $0.39 | $0.20 |

Margin per server-hour for chat at DFly's peak, at list prices: Spot
+$4.44, 3-year -$0.73, Flex-start -$1.77, 1-year -$6.09, on demand
-$12.57. List prices would have to rise 1.08 times to cover a 3-year
commitment, 1.68 times for 1-year and 2.39 times for on demand.

The agentic row bills input in Artificial Analysis's agentic mix: 7 cache
hits and 2 new input tokens for every output token. So 7 of every 9 input
tokens earn $0.003 per million. The server prefills all 9, because it
keeps no prefix cache. Its rows come from the 2026-12-23 sweep of the
same configuration, which has 8 input tokens per output token. At 8k
contexts the KV cache holds about 33 requests, so 32 is the top of that
sweep. Agentic traffic needs 1.46 times the list price to cover even
Spot.

## What would change the answer

- **Prefix caching.** Cache hits are 70 % of agentic tokens, and they bill
  at 4 % of the new-input price. A server that skips their prefill would
  spend its time on the tokens that pay. The model's README lists prefix
  caching as off: the compressed indexer and Engram keep no per-block
  state to share.
- **Larger DFly steps.** The peak stops at about 85 running requests
  because of the 1,024-token step. A rejection sampler that needs less
  HBM at 2,048 tokens would let the step grow. I haven't tested how much
  that adds.
- **A price for speed.** Up to 16 requests, each user gets 1.3 to 3.7
  times DeepInfra's median speed. At 16 requests the revenue at list
  price falls 2 % short of Spot cost, and a 3-year commitment needs 2.17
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
- At concurrency 1 the recommended configuration adds the second path. It
  cut TPOT 4.8 to 5.8 % on the README's standard tasks and left sonnet 1k
  / 1k unchanged (653 against 650 tok/s).

## Reproduce

From `scripts/hy4_flash/` after `./prepare_data.sh`:

```bash
dfx/conc_drive.sh                                    # the two sweeps above
python3 cost_model.py bench_hy4/sweep_CT7 1024 chat  # DFly speed and margin
python3 cost_model.py bench_hy4/sweep_CNS 1024 chat  # no speculation
python3 cost_model.py bench_hy4/sweep_SW7 8192 agentic  # from dfx/sweep_drive.sh
```

`cost_model.py` holds the prices above, with their sources.
