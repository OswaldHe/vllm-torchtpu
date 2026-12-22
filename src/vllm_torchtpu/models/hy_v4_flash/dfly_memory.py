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

import collections
import functools
from typing import Any

import jax
import jax.numpy as jnp
import torch
from torch.tpu import pallas

from vllm_torchtpu.kernels.hy_v4_flash import token_memory_sc
from vllm_torchtpu.kernels.sparse_core.support import get_sparse_core_info

# Match lengths the rates are kept for (index = n; 0 is unused), in a table
# for matches in the request's own text and one, after it, for matches in
# other requests' (`SHARED`).
NUM_RATES = 9
# Added to the match length of a continuation found in another request's
# text; the shared memory searches the texts of the SHARED_ROWS most
# recently finished requests, in steps of up to SHARED_MAX_ROWS requests.
SHARED = 16
SHARED_ROWS = 32
SHARED_MAX_ROWS = 8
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
# Columns of the route state before its blocks of proposed tokens.
_STATE = 5
# Splice points the route searches: the drafter's last draft and earlier ones
# every SPLICE_STRIDE (`splice_points`).
NUM_SPLICES = 3
SPLICE_STRIDE = 2
# The adaptive skip threshold's cost model, measured for Hy4-Flash FP8 on a
# v6e-8 (TP8 + EP): a step of B requests takes about STEP_US + B *
# STEP_REQUEST_US, and each draft it verifies about VERIFY_TOKEN_US more
# (what skipping saved per skipped draft, at 1 and 8 requests alike).
STEP_US = 5800.0
STEP_REQUEST_US = 800.0
VERIFY_TOKEN_US = 50.0


class SlotTable:
    """Host map of request ids to rows of `history`, reused as requests
    finish: the row freed longest ago first, so that finished requests'
    texts stay for the shared memory (`retired`) as long as they can."""

    def __init__(self, num_slots: int) -> None:
        self.num_slots = num_slots
        self._slot: dict[str, int] = {}
        self._free = collections.deque(range(num_slots))
        # Rows of finished requests still holding their text, oldest first.
        self._retired: list[int] = []

    def retired(self, count: int) -> list[int]:
        """Up to `count` rows of finished requests' texts, the newest first,
        padded with the scratch row (`num_slots`)."""
        rows = self._retired[::-1][:count]
        return rows + [self.num_slots] * (count - len(rows))

    def rows(self, live: object, req_ids: list[str]) -> tuple[list[int], list[int]]:
        """Each of `req_ids`' rows, and the rows newly given out. Rows of
        requests not in `live` (a container of request ids) are freed
        first."""
        for req_id in [r for r in self._slot if r not in live]:  # type: ignore[operator]
            slot = self._slot.pop(req_id)
            self._free.append(slot)
            self._retired.append(slot)
        out, new = [], []
        for req_id in req_ids:
            slot = self._slot.get(req_id)
            if slot is None:
                slot = self._free.popleft()
                if slot in self._retired:
                    self._retired.remove(slot)
                self._slot[req_id] = slot
                new.append(slot)
            out.append(slot)
        return out, new


def splice_points(drafts: int, window: int, max_n: int) -> tuple[int, ...]:
    """The drafter's draft counts after which the route weighs the memory's
    continuation of its drafts: its last draft and up to `NUM_SPLICES - 1`
    earlier ones, every `SPLICE_STRIDE`; none when its drafts fill the
    window or, with the anchor's token, a whole suffix (`max_n`)."""
    if drafts >= min(window, max_n):
        return ()
    return tuple(
        sorted({max(drafts - SPLICE_STRIDE * i, 1) for i in range(NUM_SPLICES)})
    )


def initial_rates(device: torch.device) -> torch.Tensor:
    """`[2 * NUM_RATES, 2]` f32 (accepted, trials) running sums at the
    prior: for matches in the request's own text, then in others'."""
    rates = torch.tensor(PRIOR, dtype=torch.float32, device=device)
    return rates.expand(2 * NUM_RATES, 2).clone()


def initial_local_rates(slots: int, device: torch.device) -> torch.Tensor:
    """`[slots, 2 * NUM_RATES, 2]` f32 (accepted, trials) sums of each
    request's own memory outcomes, as `initial_rates` lays them out, none
    yet (`clear_rows` resets a slot's)."""
    return torch.zeros(slots, 2 * NUM_RATES, 2, dtype=torch.float32, device=device)


def initial_calibration(drafts: int, device: torch.device) -> torch.Tensor:
    """`[drafts, NUM_BUCKETS, 2]` f32 (accepted, trials) running sums at
    each bucket's midpoint."""
    mid = torch.arange(NUM_BUCKETS, dtype=torch.float32, device=device)
    mid = (mid + 0.5) / NUM_BUCKETS
    trials = torch.full_like(mid, BUCKET_PRIOR_TRIALS)
    prior = torch.stack([mid * BUCKET_PRIOR_TRIALS, trials], dim=1)
    return prior.expand(drafts, NUM_BUCKETS, 2).clone()


def initial_route_state(slots: int, drafts: int, device: torch.device):
    """`[slots, 5 + 4 * drafts]` int32 per-slot proposals of the last step,
    for `calibrate` to score: the memory's match length (0: none) and valid
    tokens, the splice's (the memory's continuation of the drafter's first
    drafts) and its splice point, then the memory's tokens, the drafter's
    drafts, their buckets (-1: none) and the splice's tokens (-1: none), by
    position."""
    state = torch.full(
        (slots, _STATE + 4 * drafts), -1, dtype=torch.int32, device=device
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
    tail_len: torch.Tensor | None = None,
    sources: torch.Tensor | None = None,
    source_ends: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """`(tokens [rows, length], match [rows], valid [rows])`: the
    continuation of the most recent earlier occurrence of the longest suffix
    (`min_n..max_n` tokens) ending at each row's anchor, its match length (0:
    none) and how many of its tokens are committed ones. With `tail`
    (`[rows, T]`, T < `max_n`), the suffix is that of the anchor's text
    continued by the first `tail_len` (`[rows]`, default T) tokens of the
    tail. With `sources` and `source_ends` (`[rows]`), each row searches row
    `sources[i]` of `history` (another request's text) up to its last
    position `source_ends[i]` instead of its own text before its anchor.
    With `sc_op` (`sc_lookup_op(min_n, max_n, length, T)`, made outside the
    traced code), searched on the SparseCores
    (`kernels/hy_v4_flash/token_memory_sc.py`)."""
    num_tail = 0 if tail is None else tail.shape[1]
    if tail is not None and tail_len is None:
        tail_len = torch.full_like(row_slots, num_tail)
    if sources is None or source_ends is None:
        sources, source_ends = row_slots, anchor
    if sc_op is not None:
        args = [history, row_slots.to(torch.int32), anchor.to(torch.int32)]
        args += [sources.to(torch.int32), source_ends.to(torch.int32)]
        if tail is not None and tail_len is not None:
            args += [tail.to(torch.int32), tail_len.to(torch.int32)]
        out = sc_op(*args)
        return out[:, :length], out[:, length], out[:, length + 1]
    h = history[row_slots]  # [rows, L]
    hs = history[sources]  # the text searched
    rows, width = h.shape
    a = torch.clamp(anchor.to(torch.int64), 0, width - 1).reshape(rows, 1)
    s_end = torch.clamp(source_ends.to(torch.int64), 0, width - 1).reshape(rows, 1)
    e = torch.arange(width, device=h.device).unsqueeze(0)  # candidate ends
    run = (e < s_end) & (hs >= 0)
    score = torch.zeros((rows, width), dtype=torch.int32, device=h.device)
    used = torch.zeros_like(a)
    if tail is not None and tail_len is not None:
        used = torch.clamp(tail_len.to(torch.int64), 0, num_tail).reshape(rows, 1)
    for k in range(max_n):
        # The suffix's k-th last token: from the tail, or the history.
        want = h.gather(1, torch.clamp(a - (k - used), 0, width - 1))  # [rows, 1]
        known = a >= k - used
        if tail is not None and k < num_tail:
            drafted = tail.gather(1, torch.clamp(used - 1 - k, 0, num_tail - 1))
            want = torch.where(k < used, drafted.to(h.dtype), want)
            known = known | (k < used)
        shifted = torch.nn.functional.pad(hs, (k, 0), value=-1)[:, :width]
        run = run & (shifted == want) & known
        score = score + run.to(torch.int32)
    key = torch.where(score >= min_n, score.to(torch.int64) * width + e, -1)
    best = key.max(dim=1).values
    match = torch.where(best >= 0, best // width, 0).to(torch.int32)
    end = torch.where(best >= 0, best % width, 0).unsqueeze(1)
    j = torch.arange(1, length + 1, device=h.device).unsqueeze(0)
    tokens = hs.gather(1, torch.clamp(end + j, max=width - 1))
    valid = torch.where(match > 0, torch.clamp(s_end - end, 0, length)[:, 0], 0)
    return tokens, match, valid.to(torch.int32)


def shared_lookup(
    history: torch.Tensor,
    row_slots: torch.Tensor,
    anchor: torch.Tensor,
    shared_rows: torch.Tensor,
    *,
    min_n: int,
    max_n: int,
    length: int,
    sc_op: Any = None,
    tail: torch.Tensor | None = None,
    tail_len: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """`lookup` in each row's own text and, where that finds nothing, in the
    texts of `shared_rows` (`[R]` rows of finished requests, the newest
    first; the scratch row, which padding writes to, for none): their longest
    match, the newest row's on a tie, its match length plus `SHARED`. All in
    one search, one query per row and text."""
    rows, r = row_slots.shape[0], shared_rows.shape[0]
    kw = dict(min_n=min_n, max_n=max_n, length=length, sc_op=sc_op)
    if r == 0:
        return lookup(history, row_slots, anchor, tail=tail, tail_len=tail_len, **kw)
    width = history.shape[1]
    positions = torch.arange(width, device=history.device)
    ends = torch.where(history[shared_rows] >= 0, positions, -1).max(dim=1).values
    ends = torch.where(shared_rows == history.shape[0] - 1, -1, ends)

    def every(x: torch.Tensor) -> torch.Tensor:
        """`x`'s rows, then each repeated for every shared text."""
        return torch.cat([x, x.repeat_interleave(r, dim=0)])

    tokens, match, valid = lookup(
        history,
        every(row_slots),
        every(anchor),
        tail=None if tail is None else every(tail),
        tail_len=None if tail_len is None else every(tail_len),
        sources=torch.cat([row_slots, shared_rows.repeat(rows)]),
        source_ends=torch.cat([anchor.to(ends.dtype), ends.repeat(rows)]),
        **kw,
    )
    found = match[rows:].view(rows, r).to(torch.int64)
    newest = torch.arange(r - 1, -1, -1, device=found.device)
    best = (found * r + newest).argmax(dim=1, keepdim=True)
    s_match = found.gather(1, best)[:, 0]
    s_valid = valid[rows:].view(rows, r).gather(1, best)[:, 0]
    s_tokens = tokens[rows:].view(rows, r, -1)
    s_tokens = s_tokens.gather(1, best.unsqueeze(2).expand(-1, 1, s_tokens.shape[2]))
    shared = (match[:rows] == 0) & (s_match > 0)
    match = torch.where(shared, s_match + SHARED, match[:rows].to(torch.int64))
    valid = torch.where(shared, s_valid, valid[:rows])
    tokens = torch.where(shared.unsqueeze(1), s_tokens[:, 0], tokens[:rows])
    return tokens, match.to(torch.int32), valid


def _rate_index(match: torch.Tensor) -> torch.Tensor:
    """Each match's row of the rates: its length's, in the own-text table or
    (`SHARED` added) the other texts' one."""
    m = match.to(torch.int64)
    shared = m >= SHARED
    return torch.clamp(m - SHARED * shared, max=NUM_RATES - 1) + NUM_RATES * shared


@functools.cache
def sc_lookup_op(min_n: int, max_n: int, length: int, tail: int = 0):
    """`lookup` on the SparseCores as one op: `[rows, length + 2]` int32,
    the tokens, then the match and the valid count. The op takes the history,
    each row's slot, anchor, searched row and its end; with `tail`, then the
    `[rows, tail]` tail after the anchors and each row's tail length."""
    info = get_sparse_core_info()
    assert info is not None, "no SparseCore on this chip"

    def search(history, slots, anchor, sources, ends, tail_tokens, tail_len=None):
        tokens, match, valid = token_memory_sc.token_memory_lookup(
            history,
            slots,
            anchor,
            min_n=min_n,
            max_n=max_n,
            length=length,
            sc_info=info,
            tail=tail_tokens,
            tail_len=tail_len,
            sources=sources,
            source_ends=ends,
        )
        return jnp.concatenate([tokens, match[:, None], valid[:, None]], axis=1)

    def run(
        history: jax.Array,
        slots: jax.Array,
        anchor: jax.Array,
        sources: jax.Array,
        ends: jax.Array,
    ) -> jax.Array:
        return search(history, slots, anchor, sources, ends, None)

    def run_tail(
        history: jax.Array,
        slots: jax.Array,
        anchor: jax.Array,
        sources: jax.Array,
        ends: jax.Array,
        tail: jax.Array,
        tail_len: jax.Array,
    ) -> jax.Array:
        return search(history, slots, anchor, sources, ends, tail, tail_len)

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
    k = (state.shape[1] - _STATE) // 4
    match, valid = state[:, 0].to(torch.int64), state[:, 1:2]
    smatch, svalid, d = state[:, 2].to(torch.int64), state[:, 3:4], state[:, 4:5]
    memory, drafts, buckets, spliced = state[:, _STATE:].split(k, dim=1)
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
    # The splice after the drafter's first d drafts, scored only where all d
    # were right (as its own match length's memory continuation).
    in_splice = (j >= d) & (j < d + svalid)
    right_s = ((spliced == truth) & reach & in_splice) | (j < d)
    ms = torch.cumprod(right_s.to(torch.int32), dim=1).sum(dim=1) - d[:, 0]
    limit_s = torch.clamp(torch.minimum(svalid, known.unsqueeze(1) - d), 0, k)[:, 0]
    trials_s = ms + (ms < limit_s).to(ms.dtype)
    use_s = (verified & (smatch > 0) & (md[:, 0] >= d[:, 0])).to(torch.float32)
    sums = torch.cat([sums, torch.stack([ms * use_s, trials_s * use_s], dim=1)])
    index = _rate_index(torch.cat([match, smatch]))
    prior = torch.tensor(PRIOR, dtype=rates.dtype, device=rates.device)
    rates = _accumulate(rates, index, sums, prior)
    if local is not None:
        at = row_slots.to(torch.int64).repeat(2) * local.shape[1] + index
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
    splice_points: tuple[int, ...] = (),
) -> tuple[torch.Tensor, torch.Tensor]:
    """`(drafts [rows, K], route state [rows, 5 + 4 * K])`.

    `drafts` `[rows, K]` holds the drafter's first `D = probs.shape[1]`
    drafts, `probs` `[rows, D]` their probabilities; `tokens`, `match` and
    `valid` are `lookup`'s; `local` `[rows, 2 * NUM_RATES, 2]` holds each row's
    request's own memory outcomes; `splice` holds `lookup`'s `(tokens [rows,
    S, >= K - min(splice_points)], match [rows, S], valid [rows, S])` for the
    anchor's text continued by the first `splice_points[i]` drafts. The
    drafter's branch is its drafts, or its first `splice_points[i]` followed
    by that splice; of it and the memory's route, each row takes the one
    with the longest expected accepted length, and the drafts whose survival
    is below `skip_below` become `skipped_token`. The state holds the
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
    # The drafter's branch: its drafts, or its first drafts up to a splice
    # point followed by the memory's continuation of them, whichever is
    # expected to be accepted furthest.
    branch, survival_b, spliced = drafts, survival_d, torch.full_like(drafts, -1)
    at, smatch, svalid = torch.full_like(match, d), match * 0, match * 0
    for i, point in enumerate(splice_points if splice is not None else ()):
        assert splice is not None and 0 < point <= d
        s_tokens, s_match, s_valid = (x[:, i] for x in splice)
        qs = _memory_rate(rates, local, s_match).unsqueeze(1)
        has = (
            (j >= point)
            & (j < point + s_valid.unsqueeze(1))
            & (s_match > 0).unsqueeze(1)
        )
        cont = torch.nn.functional.pad(s_tokens[:, : k - point], (point, 0))
        cont = torch.where(has, cont.to(drafts.dtype), drafts)
        rate = torch.where(j < point, rate_d, torch.where(has, qs, 0.0))
        survival_s = torch.cumprod(rate, dim=1)
        better = survival_s.sum(1) > survival_b.sum(1)
        b = better.unsqueeze(1)
        branch = torch.where(b, cont, branch)
        survival_b = torch.where(b, survival_s, survival_b)
        spliced = torch.where(b, torch.where(has, cont, -1), spliced)
        at = torch.where(better, point, at)
        smatch = torch.where(better, s_match.to(match.dtype), smatch)
        svalid = torch.where(better, s_valid.to(match.dtype), svalid)
    memory = (match > 0) & (survival_m.sum(1) > survival_b.sum(1))
    out = torch.where(memory.unsqueeze(1), tokens, branch)
    survival = torch.where(memory.unsqueeze(1), survival_m, survival_b)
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
        at.unsqueeze(1),
        tokens[:, :k],
        drafts,
        buckets,
        spliced,
    ]
    return out, torch.cat([x.to(torch.int32) for x in state], dim=1)


def _memory_rate(
    rates: torch.Tensor, local: torch.Tensor | None, match: torch.Tensor
) -> torch.Tensor:
    """`[rows]` acceptance rate of memory proposals of match length `match`:
    the shared rate, with each request's own outcomes when `local`."""
    index = _rate_index(match)
    q = (rates[:, 0] / rates[:, 1])[index]
    if local is None:
        return q
    own = local.gather(1, index.view(-1, 1, 1).expand(-1, 1, 2)).squeeze(1)
    return (q * LOCAL_PRIOR_TRIALS + own[:, 0]) / (LOCAL_PRIOR_TRIALS + own[:, 1])
