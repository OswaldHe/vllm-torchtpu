# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""A device-resident token memory that proposes DFly drafts.

Every request owns a row of `history` (`[slots + 1, length]` int32, -1 where
nothing was written) that holds its tokens by position: each step writes the
target's input tokens at their positions, then the new bonus token at its
anchor. A verify window starts at the previous step's bonus, so the row up to
the anchor holds exactly the request's committed tokens; later positions may
hold rejected drafts, which later windows overwrite.

`lookup` proposes the continuation of the most recent earlier occurrence of
the longest suffix (`min_n` to `max_n` tokens) ending at the anchor. The
memory is the request's own text, written as it is verified, so the
proposals follow it as it grows (an associative memory over n-gram keys,
updated every step, as a linear-attention state is).

`route` chooses, per request, between the drafter's drafts and the memory's
by expected accepted length, and skips the drafts unlikely to survive. Both
estimates are learned online from the verify outcomes (`calibrate`), as a
test-time state update with no gradient:
- the memory's acceptance rate per match length: its k-th draft survives
  with `rate ** k`. Each request also counts its own memory's outcomes
  (`initial_local_rates`), against which the shared rate weighs as
  `LOCAL_PRIOR_TRIALS` trials: a request whose text repeats itself exactly
  (code) comes to trust its memory more than one that only echoes its
  structure (json);
- the drafter's acceptance rate per draft position and bucket of its
  softmax probability (a calibration table): its k-th draft survives with
  the product of its first k drafts' rates.
Both routes learn from every verified step, whichever was taken: the step's
committed tokens (its accepted drafts and bonus) are the target's own
continuation, against which each route's proposals are scored (shadow
verification). A proposal counts only while every earlier one was right
and the committed tokens reach it, so each rate estimates acceptance given
the drafts before.

The last row of `history` is a scratch row for padding rows and tokens.
"""

from __future__ import annotations

import functools
from typing import Any

import jax
import jax.numpy as jnp
import torch
from torch.tpu import pallas

from vllm_torchtpu.kernels.hy_v4_flash import token_memory_sc
from vllm_torchtpu.kernels.sparse_core.support import get_sparse_core_info

# Match lengths the rates are kept for (index = n; 0 is unused).
NUM_RATES = 9
# Weight of the past in the rates' running sums, per step with outcomes.
DECAY = 0.995
# Prior per match length: (accepted, trials), a rate of 0.5 over 4 trials.
PRIOR = (2.0, 4.0)
# Trials the shared memory rate weighs as against a request's own outcomes.
LOCAL_PRIOR_TRIALS = 8.0
# Probability buckets of the drafter's calibration, and the trials of each
# bucket's prior (at its midpoint: an unseen bucket trusts the drafter).
NUM_BUCKETS = 16
BUCKET_PRIOR_TRIALS = 4.0
# Columns of the route state before the drafter's buckets.
_STATE = 4
# The adaptive skip threshold's cost model, measured for Hy4-Flash FP8 on a
# v6e-8 (TP8 + EP): a step of B requests takes about STEP_US + B *
# STEP_REQUEST_US, and each draft it verifies about VERIFY_TOKEN_US more
# (what skipping saved per skipped draft, at 1 and 8 requests alike).
STEP_US = 5800.0
STEP_REQUEST_US = 800.0
VERIFY_TOKEN_US = 50.0


class SlotTable:
    """Host map of request ids to rows of `history`, reused as requests
    finish."""

    def __init__(self, num_slots: int) -> None:
        self.num_slots = num_slots
        self._slot: dict[str, int] = {}
        self._free = list(range(num_slots - 1, -1, -1))

    def rows(self, live: object, req_ids: list[str]) -> tuple[list[int], list[int]]:
        """Each of `req_ids`' rows, and the rows newly given out. Rows of
        requests not in `live` (a container of request ids) are freed
        first."""
        for req_id in [r for r in self._slot if r not in live]:  # type: ignore[operator]
            self._free.append(self._slot.pop(req_id))
        out, new = [], []
        for req_id in req_ids:
            slot = self._slot.get(req_id)
            if slot is None:
                slot = self._free.pop()
                self._slot[req_id] = slot
                new.append(slot)
            out.append(slot)
        return out, new


def initial_rates(device: torch.device) -> torch.Tensor:
    """`[NUM_RATES, 2]` f32 (accepted, trials) running sums at the prior."""
    rates = torch.tensor(PRIOR, dtype=torch.float32, device=device)
    return rates.expand(NUM_RATES, 2).clone()


def initial_local_rates(slots: int, device: torch.device) -> torch.Tensor:
    """`[slots, NUM_RATES, 2]` f32 (accepted, trials) sums of each request's
    own memory outcomes, none yet (`clear_rows` resets a slot's)."""
    return torch.zeros(slots, NUM_RATES, 2, dtype=torch.float32, device=device)


def initial_calibration(drafts: int, device: torch.device) -> torch.Tensor:
    """`[drafts, NUM_BUCKETS, 2]` f32 (accepted, trials) running sums at
    each bucket's midpoint."""
    mid = torch.arange(NUM_BUCKETS, dtype=torch.float32, device=device)
    mid = (mid + 0.5) / NUM_BUCKETS
    trials = torch.full_like(mid, BUCKET_PRIOR_TRIALS)
    prior = torch.stack([mid * BUCKET_PRIOR_TRIALS, trials], dim=1)
    return prior.expand(drafts, NUM_BUCKETS, 2).clone()


def initial_route_state(slots: int, drafts: int, device: torch.device):
    """`[slots, 4 + 3 * drafts]` int32 per-slot proposals of the last step,
    for `calibrate` to score: the memory's match length (0: none) and valid
    tokens, the splice's (the memory's continuation of the drafter's
    drafts), the memory's tokens, then the drafter's drafts followed by the
    splice's, and the drafts' buckets (-1: none)."""
    state = torch.full(
        (slots, _STATE + 3 * drafts), -1, dtype=torch.int32, device=device
    )
    state[:, :_STATE] = 0
    return state


def calibrated(calibration: torch.Tensor, probs: torch.Tensor) -> torch.Tensor:
    """`[rows, D]`: the acceptance rate `calibration` holds for each of
    `probs`' (`[rows, D]`) drafts, by its position and probability bucket."""
    d = probs.shape[1]
    table = calibration[:d, :, 0] / calibration[:d, :, 1]  # [D, B]
    return table.gather(1, _buckets(probs).to(torch.int64).T).T


def _buckets(probs: torch.Tensor) -> torch.Tensor:
    return torch.clamp((probs * NUM_BUCKETS).to(torch.int32), 0, NUM_BUCKETS - 1)


def write_tokens(
    history: torch.Tensor,
    row_slots: torch.Tensor,
    input_ids: torch.Tensor,
    positions: torch.Tensor,
    query_start_loc: torch.Tensor,
    num_reqs: torch.Tensor,
) -> torch.Tensor:
    """`history` with the step's tokens at their positions.

    `row_slots` is `[rows]` (padding rows on the scratch row), `input_ids`
    and `positions` `[T]`, `query_start_loc` `[rows + 1]` or longer."""
    tokens = input_ids.shape[0]
    rows = row_slots.shape[0]
    scratch = history.shape[0] - 1
    t = torch.arange(tokens, dtype=torch.int32, device=input_ids.device)
    ends = query_start_loc[1 : rows + 1]
    # The request of each token: how many requests end at or before it.
    row = (t.unsqueeze(1) >= ends.unsqueeze(0)).sum(dim=1, dtype=torch.int32)
    # A gather: an index taken from a 0-d tensor would be a host value.
    last = torch.clamp(num_reqs, max=rows).reshape(1)
    live = (row < num_reqs) & (t < query_start_loc.index_select(0, last))
    slot = torch.where(live, row_slots[torch.clamp(row, max=rows - 1)], scratch)
    pos = torch.clamp(positions[:tokens].to(torch.int32), 0, history.shape[1] - 1)
    flat = slot.to(torch.int64) * history.shape[1] + pos.to(torch.int64)
    out = history.flatten().index_put((flat,), input_ids.to(torch.int32))
    return out.view_as(history)


def write_bonus(
    history: torch.Tensor,
    row_slots: torch.Tensor,
    anchor: torch.Tensor,
    bonus: torch.Tensor,
) -> torch.Tensor:
    """`history` with each row's bonus token at its anchor (`[rows]`)."""
    pos = torch.clamp(anchor.to(torch.int64), 0, history.shape[1] - 1)
    flat = row_slots.to(torch.int64) * history.shape[1] + pos
    out = history.flatten().index_put((flat,), bonus.to(torch.int32))
    return out.view_as(history)


def clear_rows(
    history: torch.Tensor, local: torch.Tensor, slots: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """`history` with rows `slots` (`[n]`, the scratch row for none) at -1,
    and `local` with their rates at none."""
    cleared = torch.zeros(history.shape[0], dtype=torch.bool, device=history.device)
    cleared = cleared.index_put(
        (slots.to(torch.int64),), torch.ones_like(slots, dtype=torch.bool)
    )
    history = torch.where(cleared.unsqueeze(1), -1, history)
    return history, torch.where(cleared.view(-1, 1, 1), 0.0, local)


def lookup(
    history: torch.Tensor,
    row_slots: torch.Tensor,
    anchor: torch.Tensor,
    *,
    min_n: int,
    max_n: int,
    length: int,
    sc_op: Any = None,
    tail: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """`(tokens [rows, length], match [rows], valid [rows])`: the
    continuation of the most recent earlier occurrence of the longest suffix
    (`min_n..max_n` tokens) ending at each row's anchor, its match length (0:
    none) and how many of its tokens are committed ones. With `tail`
    (`[rows, T]`, T < `max_n`), the suffix is that of the anchor's text
    continued by the tail's tokens. With `sc_op` (`sc_lookup_op(min_n,
    max_n, length, T)`, made outside the traced code), searched on the
    SparseCores (`kernels/hy_v4_flash/token_memory_sc.py`)."""
    num_tail = 0 if tail is None else tail.shape[1]
    if sc_op is not None:
        args = [history, row_slots.to(torch.int32), anchor.to(torch.int32)]
        if tail is not None:
            args.append(tail.to(torch.int32))
        out = sc_op(*args)
        return out[:, :length], out[:, length], out[:, length + 1]
    h = history[row_slots]  # [rows, L]
    rows, width = h.shape
    a = torch.clamp(anchor.to(torch.int64), 0, width - 1).reshape(rows, 1)
    e = torch.arange(width, device=h.device).unsqueeze(0)  # candidate ends
    run = (e < a) & (h >= 0)
    score = torch.zeros((rows, width), dtype=torch.int32, device=h.device)
    for k in range(max_n):
        if k < num_tail:
            assert tail is not None
            want = tail[:, num_tail - 1 - k : num_tail - k].to(h.dtype)
            known = torch.ones_like(a, dtype=torch.bool)
        else:
            want = h.gather(1, torch.clamp(a - (k - num_tail), min=0))  # [rows, 1]
            known = a >= k - num_tail
        shifted = torch.nn.functional.pad(h, (k, 0), value=-1)[:, :width]
        run = run & (shifted == want) & known
        score = score + run.to(torch.int32)
    key = torch.where(score >= min_n, score.to(torch.int64) * width + e, -1)
    best = key.max(dim=1).values
    match = torch.where(best >= 0, best // width, 0).to(torch.int32)
    end = torch.where(best >= 0, best % width, 0).unsqueeze(1)
    j = torch.arange(1, length + 1, device=h.device).unsqueeze(0)
    tokens = h.gather(1, torch.clamp(end + j, max=width - 1))
    valid = torch.where(match > 0, torch.clamp(a - end, 0, length)[:, 0], 0)
    return tokens, match, valid.to(torch.int32)


@functools.cache
def sc_lookup_op(min_n: int, max_n: int, length: int, tail: int = 0):
    """`lookup` on the SparseCores as one op: `[rows, length + 2]` int32,
    the tokens, then the match and the valid count; with `tail`, the op
    takes the `[rows, tail]` tail after the anchors."""
    info = get_sparse_core_info()
    assert info is not None, "no SparseCore on this chip"

    def search(history, slots, anchor, tail_tokens):
        tokens, match, valid = token_memory_sc.token_memory_lookup(
            history,
            slots,
            anchor,
            min_n=min_n,
            max_n=max_n,
            length=length,
            sc_info=info,
            tail=tail_tokens,
        )
        return jnp.concatenate([tokens, match[:, None], valid[:, None]], axis=1)

    def run(history: jax.Array, slots: jax.Array, anchor: jax.Array) -> jax.Array:
        return search(history, slots, anchor, None)

    def run_tail(
        history: jax.Array, slots: jax.Array, anchor: jax.Array, tail: jax.Array
    ) -> jax.Array:
        return search(history, slots, anchor, tail)

    def fake(history: torch.Tensor, slots: torch.Tensor, *_: torch.Tensor):
        return history.new_empty((slots.shape[0], length + 2), dtype=torch.int32)

    name = f"pallas::hy4_token_memory_sc_{min_n}_{max_n}_{length}_{tail}"
    op = pallas.jax_op(name, run_tail if tail else run)
    op.register_fake(fake)
    return op


def calibrate(
    rates: torch.Tensor,
    calibration: torch.Tensor,
    route_state: torch.Tensor,
    row_slots: torch.Tensor,
    truth: torch.Tensor,
    known: torch.Tensor,
    verified: torch.Tensor,
    local: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """`(rates, calibration, local)` after scoring each `verified` row's last
    proposals (`route_state[slot]`) against its committed tokens (`truth`
    `[rows, >= K]`, the first `known` of them real). The memory's adds a
    geometric trial per right token and one for its first wrong one to its
    match length's rate, and to its request's in `local`, as the splice's
    does where the drafts before it were all right; the drafter's adds each
    draft scored to its position and bucket."""
    state = route_state[row_slots]
    k = (state.shape[1] - _STATE) // 3
    match, valid = state[:, 0].to(torch.int64), state[:, 1:2]
    smatch, svalid = state[:, 2].to(torch.int64), state[:, 3:4]
    memory, drafts, buckets = state[:, _STATE:].split(k, dim=1)
    truth = truth[:, :k]
    j = torch.arange(k, device=state.device).unsqueeze(0)
    reach = j < known.unsqueeze(1)
    right = (memory == truth) & reach & (j < valid)
    m = torch.cumprod(right.to(torch.int32), dim=1).sum(dim=1)
    limit = torch.clamp(torch.minimum(valid[:, 0], known), max=k)
    trials = m + (m < limit).to(m.dtype)
    use = (verified & (match > 0)).to(torch.float32)
    sums = torch.stack([m * use, trials * use], dim=1)
    proposed = buckets >= 0
    right = (drafts == truth) & reach & proposed
    md = torch.cumprod(right.to(torch.int32), dim=1).sum(dim=1, keepdim=True)
    # The splice after the drafter's d drafts, scored only where all d were
    # right (as its own match length's memory continuation).
    d = proposed.sum(dim=1, keepdim=True)
    spliced = (j >= d) & (j < d + svalid)
    right_s = ((drafts == truth) & reach & spliced) | (j < d)
    ms = torch.cumprod(right_s.to(torch.int32), dim=1).sum(dim=1) - d[:, 0]
    limit_s = torch.clamp(torch.minimum(svalid, known.unsqueeze(1) - d), 0, k)[:, 0]
    trials_s = ms + (ms < limit_s).to(ms.dtype)
    use_s = (verified & (smatch > 0) & (md[:, 0] >= d[:, 0])).to(torch.float32)
    sums = torch.cat([sums, torch.stack([ms * use_s, trials_s * use_s], dim=1)])
    index = torch.clamp(torch.cat([match, smatch]), max=NUM_RATES - 1)
    prior = torch.tensor(PRIOR, dtype=rates.dtype, device=rates.device)
    rates = _accumulate(rates, index, sums, prior)
    if local is not None:
        at = row_slots.to(torch.int64).repeat(2) * NUM_RATES + index
        local = local.view(-1, 2).index_add(0, at, sums).view(local.shape)
    seen = verified.unsqueeze(1) & proposed & reach & (j <= md)
    ok = seen & (j < md)
    sums = torch.stack([ok, seen], dim=-1).to(torch.float32).reshape(-1, 2)
    index = (j * NUM_BUCKETS + torch.clamp(buckets, min=0).to(torch.int64)).reshape(-1)
    flat = calibration[:k].reshape(-1, 2)
    flat_prior = initial_calibration(k, calibration.device).reshape(-1, 2)
    flat = _accumulate(flat, index, sums, flat_prior)
    calibration = torch.cat([flat.view(k, NUM_BUCKETS, 2), calibration[k:]])
    return rates, calibration, local


def _accumulate(
    sums: torch.Tensor, index: torch.Tensor, added: torch.Tensor, prior: torch.Tensor
) -> torch.Tensor:
    """`[n, 2]` running sums with `added` (`[m, 2]`) at `index` (`[m]`);
    each entry that gains trials first decays towards `prior`."""
    new = torch.zeros_like(sums).index_add(0, index, added)
    gained = new[:, 1:] > 0
    decayed = DECAY * sums + (1 - DECAY) * prior
    return torch.where(gained, decayed + new, sums)


def route(
    drafts: torch.Tensor,
    probs: torch.Tensor,
    tokens: torch.Tensor,
    match: torch.Tensor,
    valid: torch.Tensor,
    rates: torch.Tensor,
    calibration: torch.Tensor,
    live: torch.Tensor,
    local: torch.Tensor | None = None,
    splice: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
    *,
    skip_below: torch.Tensor,
    skipped_token: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """`(drafts [rows, K], route state [rows, 2 + 3 * K])`.

    `drafts` `[rows, K]` holds the drafter's first `D = probs.shape[1]`
    drafts, `probs` `[rows, D]` their probabilities; `tokens`, `match` and
    `valid` are `lookup`'s; `local` `[rows, NUM_RATES, 2]` holds each row's
    request's own memory outcomes; `splice` is `lookup`'s `(tokens [rows,
    K - D], match, valid)` for the anchor's text continued by the drafts,
    which then follow the drafter's. Of the memory's route and the drafter's
    (spliced), each row takes the one with the longer expected accepted
    length, and the drafts whose survival is below `skip_below` become
    `skipped_token`. The state holds both routes'
    proposals, as `initial_route_state` lays them out, for the next step's
    `calibrate`.

    `skip_below` 0 adapts the threshold to the step (`live` `[rows]` marks
    its requests): a draft pays when its survival, in tokens, beats what its
    verify time would yield at the step's expected rate, `VERIFY_TOKEN_US *
    tokens / step time`, where `tokens` is the expected accepted drafts and
    bonus tokens of all its requests. At one request writing prose that is
    ~0.015, at 8 requests drafting code ~0.25."""
    rows, k = drafts.shape
    d = probs.shape[1]
    device = drafts.device
    rate_d = calibrated(calibration, probs.float())
    buckets = _buckets(probs.float())
    if d < k:
        rate_d = torch.nn.functional.pad(rate_d, (0, k - d))
        buckets = torch.nn.functional.pad(buckets, (0, k - d), value=-1)
    q = _memory_rate(rates, local, match).unsqueeze(1)
    j = torch.arange(k, device=device).unsqueeze(0)
    has_m = (j < valid.unsqueeze(1)) & (match > 0).unsqueeze(1)
    rate_m = torch.where(has_m, q, 0.0)
    smatch = svalid = torch.zeros_like(match)
    if splice is not None and d < k:
        s_tokens, smatch, svalid = splice
        qs = _memory_rate(rates, local, smatch).unsqueeze(1)
        has_s = (j >= d) & (j < d + svalid.unsqueeze(1)) & (smatch > 0).unsqueeze(1)
        s_tokens = torch.nn.functional.pad(s_tokens[:, : k - d], (d, 0))
        drafts = torch.where(has_s, s_tokens.to(drafts.dtype), drafts)
        rate_d = torch.where(has_s, qs, rate_d)
    # Each route's rate at a position given the other's proposal there, as
    # two independent experts': while both propose the same continuation,
    # it is right unless both are wrong; at their first difference at most
    # one is right.
    tokens = tokens[:, :k].to(drafts.dtype)
    same = torch.cumprod(((tokens == drafts) & has_m & (j < d)).to(torch.int32), 1)
    split = (j == same.sum(dim=1, keepdim=True)) & has_m & (j < d)
    both = rate_d * rate_m
    agreed = both / torch.clamp(both + (1 - rate_d) * (1 - rate_m), min=1e-6)
    differ = torch.clamp(1 - both, min=1e-6)
    split_m = rate_m * (1 - rate_d) / differ
    split_d = rate_d * (1 - rate_m) / differ
    rate_m = torch.where(same > 0, agreed, torch.where(split, split_m, rate_m))
    rate_d = torch.where(same > 0, agreed, torch.where(split, split_d, rate_d))
    survival_d = torch.cumprod(rate_d, dim=1)
    survival_m = torch.cumprod(rate_m, dim=1)
    memory = (match > 0) & (survival_m.sum(1) > survival_d.sum(1))
    out = torch.where(memory.unsqueeze(1), tokens, drafts)
    survival = torch.where(memory.unsqueeze(1), survival_m, survival_d)
    live = live.to(torch.float32)
    tokens_per_step = (live * (1 + survival.sum(dim=1))).sum()
    step_us = STEP_US + STEP_REQUEST_US * live.sum()
    adaptive = VERIFY_TOKEN_US * tokens_per_step / step_us
    keep = survival >= torch.where(skip_below > 0, skip_below, adaptive)
    out = torch.where(keep, out, skipped_token)
    state = [
        match.unsqueeze(1),
        valid.unsqueeze(1),
        smatch.unsqueeze(1),
        svalid.unsqueeze(1),
        tokens[:, :k],
        drafts,
        buckets,
    ]
    return out, torch.cat([x.to(torch.int32) for x in state], dim=1)


def _memory_rate(
    rates: torch.Tensor, local: torch.Tensor | None, match: torch.Tensor
) -> torch.Tensor:
    """`[rows]` acceptance rate of memory proposals of match length `match`:
    the shared rate, with each request's own outcomes when `local`."""
    index = torch.clamp(match.to(torch.int64), max=NUM_RATES - 1)
    q = (rates[:, 0] / rates[:, 1])[index]
    if local is None:
        return q
    own = local.gather(1, index.view(-1, 1, 1).expand(-1, 1, 2)).squeeze(1)
    return (q * LOCAL_PRIOR_TRIALS + own[:, 0]) / (LOCAL_PRIOR_TRIALS + own[:, 1])
