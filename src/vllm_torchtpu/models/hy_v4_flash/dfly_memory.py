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
# text (the n-gram table, `table_lookup`).
SHARED = 16
# The n-gram table's entries per n-gram length (2**TABLE_BITS), and its hash:
# a polynomial over the tokens, then a multiplicative mix whose top bits are
# the entry (both in 32 bits, computed in int64 so that no step overflows).
TABLE_BITS = 18
_HASH_MUL = 1000003
_HASH_MIX = 0x45D9F3B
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
    texts stay for the n-gram table as long as they can."""

    def __init__(self, num_slots: int) -> None:
        self.num_slots = num_slots
        self._slot: dict[str, int] = {}
        self._free = collections.deque(range(num_slots))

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
                slot = self._free.popleft()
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
    slot, pos, _ = token_slots(
        history, row_slots, positions[: input_ids.shape[0]], query_start_loc, num_reqs
    )
    flat = slot.to(torch.int64) * history.shape[1] + pos.to(torch.int64)
    out = history.flatten().index_put((flat,), input_ids.to(torch.int32))
    return out.view_as(history)


def token_slots(
    history: torch.Tensor,
    row_slots: torch.Tensor,
    positions: torch.Tensor,
    query_start_loc: torch.Tensor,
    num_reqs: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """`(slot, position, row)` `[T]` int32 of each of the step's tokens
    (`positions` `[T]`): its request's row of `history` (the scratch row
    for padding), its position there and its request's row in the step
    (`rows` for padding)."""
    tokens, rows = positions.shape[0], row_slots.shape[0]
    scratch = history.shape[0] - 1
    t = torch.arange(tokens, dtype=torch.int32, device=positions.device)
    ends = query_start_loc[1 : rows + 1]
    # The request of each token: how many requests end at or before it.
    row = (t.unsqueeze(1) >= ends.unsqueeze(0)).sum(dim=1, dtype=torch.int32)
    # A gather: an index taken from a 0-d tensor would be a host value.
    last = torch.clamp(num_reqs, max=rows).reshape(1)
    live = (row < num_reqs) & (t < query_start_loc.index_select(0, last))
    slot = torch.where(live, row_slots[torch.clamp(row, max=rows - 1)], scratch)
    pos = torch.clamp(positions.to(torch.int32), 0, history.shape[1] - 1)
    return slot, pos, torch.where(live, row, rows)


def write_bonus(
    history: torch.Tensor,
    row_slots: torch.Tensor,
    anchor: torch.Tensor,
    bonus: torch.Tensor,
    erase: int = 0,
) -> torch.Tensor:
    """`history` with each row's bonus token at its anchor (`[rows]`) and
    the `erase` positions after it at -1 (the step's rejected drafts), so
    that each request's row holds only its verified text."""
    width = history.shape[1]
    j = torch.arange(1 + erase, device=history.device)
    pos = torch.clamp(anchor.to(torch.int64), 0, width - 1).unsqueeze(1) + j
    # Positions past the row's end go to the scratch row.
    inside = pos < width
    slot = torch.where(
        inside, row_slots.to(torch.int64).unsqueeze(1), history.shape[0] - 1
    )
    flat = slot * width + torch.where(inside, pos, 0)
    value = torch.where(j == 0, bonus.to(torch.int32).unsqueeze(1), -1)
    out = history.flatten().index_put((flat.flatten(),), value.flatten())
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


def initial_table(min_n: int, max_n: int, device: torch.device) -> torch.Tensor:
    """`[max_n - min_n + 1, 2**TABLE_BITS + 1]` int32 n-gram table, -1 for
    no entry: per n-gram length, `slot * width + end` of the latest inserted
    n-gram of each hash (`insert_ngrams`); the last column takes the inserts
    of n-grams with unknown tokens."""
    shape = (max_n - min_n + 1, (1 << TABLE_BITS) + 1)
    return torch.full(shape, -1, dtype=torch.int32, device=device)


def _ngram_keys(window: torch.Tensor, min_n: int) -> torch.Tensor:
    """`[..., W - min_n + 1]` int64 table columns of the n-grams (n = min_n
    to W) ending at the last token of `window` `[..., W]`; -1 for one with
    an unknown (negative) token."""
    w = window.to(torch.int64)
    h = torch.zeros_like(w[..., 0])
    known = torch.ones_like(h, dtype=torch.bool)
    keys = []
    for n in range(1, w.shape[-1] + 1):
        token = w[..., -n]
        known = known & (token >= 0)
        h = (h * _HASH_MUL + token + 1) & 0xFFFFFFFF
        if n >= min_n:
            mixed = ((h * _HASH_MIX) & 0xFFFFFFFF) >> (32 - TABLE_BITS)
            keys.append(torch.where(known, mixed, -1))
    return torch.stack(keys, dim=-1)


def _windows(
    history: torch.Tensor, slots: torch.Tensor, ends: torch.Tensor, size: int
) -> torch.Tensor:
    """`[..., size]` int32: the `size` tokens of rows `slots` of `history`
    up to positions `ends` (both `[...]`), -1 before a row's start."""
    width = history.shape[1]
    p = ends.to(torch.int64).unsqueeze(-1) + torch.arange(
        1 - size, 1, device=history.device
    )
    flat = slots.to(torch.int64).unsqueeze(-1) * width + torch.clamp(p, 0, width - 1)
    return torch.where(p >= 0, history.flatten()[flat], -1)


def insert_ngrams(
    table: torch.Tensor,
    history: torch.Tensor,
    slots: torch.Tensor,
    ends: torch.Tensor,
    keep: torch.Tensor,
    *,
    min_n: int,
) -> torch.Tensor:
    """`table` with the n-grams of `history` ending at rows `slots`,
    positions `ends` (`[T]`, where `keep`) as their hashes' latest. Of the
    inserts on one entry, the largest `slot * width + end` stays: a row's
    latest, and the same on every chip (a scatter's winner among equal
    indices is not, and the tensor-parallel ranks must draft alike)."""
    n_tables, cols = table.shape
    keys = _ngram_keys(_windows(history, slots, ends, min_n + n_tables - 1), min_n)
    keys = torch.where(keep.unsqueeze(1) & (keys >= 0), keys, cols - 1)
    index = torch.arange(n_tables, device=table.device) * cols + keys
    entry = slots.to(torch.int64) * history.shape[1] + ends.to(torch.int64)
    entry = entry.to(torch.int32).unsqueeze(1).expand_as(index)
    out = table.flatten().scatter_reduce(
        0, index.flatten(), entry.flatten(), reduce="amax", include_self=False
    )
    return out.view_as(table)


def table_lookup(
    history: torch.Tensor,
    table: torch.Tensor,
    window: torch.Tensor,
    own: torch.Tensor,
    *,
    min_n: int,
    length: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """`(tokens [Q, length], match [Q], valid [Q])` as `lookup` gives them,
    the match length plus `SHARED` (another text's, for the route's rates):
    the continuation, in another row of `history` than `own` (`[Q]`), after
    the latest inserted occurrence of the longest n-gram (min_n and up)
    ending `window` (`[Q, W]`) that `table` holds, its tokens checked
    against the row (a hash's entry may be another n-gram's, or one its
    row no longer holds). Rows hold only verified text (`write_bonus`), so
    a continuation runs to the row's first unknown token."""
    n_tables, cols = table.shape
    width = history.shape[1]
    keys = _ngram_keys(window, min_n)  # [Q, N]
    index = torch.arange(n_tables, device=table.device) * cols + keys.clamp(min=0)
    entry = torch.where(keys >= 0, table.flatten()[index], -1).to(torch.int64)
    slot = torch.where(entry >= 0, entry // width, own.to(torch.int64).unsqueeze(1))
    end = torch.where(entry >= 0, entry % width, 0)
    size = window.shape[1]
    got = _windows(history, slot, end, size)  # [Q, N, W]
    n = torch.arange(min_n, min_n + n_tables, device=table.device)
    tail = torch.arange(size - 1, -1, -1, device=table.device)  # from the end
    inside = tail.unsqueeze(0) < n.unsqueeze(1)  # [N, W]: the n-gram's tokens
    same = ((got == window.unsqueeze(1)) | ~inside).all(dim=-1)
    after = history.flatten()[slot * width + torch.clamp(end + 1, max=width - 1)]
    found = same & (slot != own.to(torch.int64).unsqueeze(1)) & (after >= 0)
    found = found & (end + 1 < width)
    # The longest n-gram found.
    best = torch.where(found, n, 0).argmax(dim=1, keepdim=True)
    match = torch.where(found.gather(1, best), n[best] + SHARED, 0)[:, 0]
    slot, end = slot.gather(1, best)[:, 0], end.gather(1, best)[:, 0]
    j = torch.arange(1, length + 1, device=table.device)
    p = end.unsqueeze(1) + j
    tokens = history.flatten()[
        slot.unsqueeze(1) * width + torch.clamp(p, max=width - 1)
    ]
    run = torch.cumprod(((tokens >= 0) & (p < width)).to(torch.int32), dim=1)
    valid = torch.where(match > 0, run.sum(dim=1), 0)
    return tokens, match.to(torch.int32), valid.to(torch.int32)


def text_windows(
    history: torch.Tensor,
    slots: torch.Tensor,
    anchor: torch.Tensor,
    size: int,
    tail: torch.Tensor | None = None,
    tail_len: torch.Tensor | None = None,
) -> torch.Tensor:
    """`[rows, size]` int32: the last `size` tokens of each row's text up
    to its anchor, continued by its first `tail_len[i]` tokens of `tail`
    (`[rows, T]`), for `table_lookup`."""
    text = _windows(history, slots, anchor, size)
    if tail is None or tail_len is None:
        return text
    joined = torch.cat([text, tail.to(torch.int32)], dim=1)  # [rows, size + T]
    start = tail_len.to(torch.int64).unsqueeze(1) + torch.arange(
        size, device=history.device
    )
    return joined.gather(1, start)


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
    request's own memory outcomes; `splice` holds candidate continuations
    (`lookup`'s or `table_lookup`'s) `(tokens [rows, S, >= K -
    min(splice_points)], match [rows, S], valid [rows, S])` of the anchor's
    text continued by the first `splice_points[i]` drafts (0 for none; a
    point may have several, from different texts). The drafter's branch is
    its drafts, or its first `splice_points[i]` followed by that candidate,
    which its drafts after the point weigh for or against; of all of them
    and the memory's route, each row takes the one with the longest
    expected accepted length, and the drafts whose survival is below
    `skip_below` become `skipped_token`. The state holds the proposals, as
    `initial_route_state` lays them out, for the next step's `calibrate`.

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
    # two independent experts' (`_with_drafter`).
    tokens = tokens[:, :k].to(drafts.dtype)
    drafter = rate_d
    rate_m, rate_d = _with_drafter(tokens, rate_m, has_m, drafts, drafter, 0, d)
    survival_d = torch.cumprod(rate_d, dim=1)
    survival_m = torch.cumprod(rate_m, dim=1)
    # The drafter's branch: its drafts, or its first drafts up to a splice
    # point followed by the memory's continuation of them, whichever is
    # expected to be accepted furthest.
    branch, survival_b, spliced = drafts, survival_d, torch.full_like(drafts, -1)
    at, smatch, svalid = torch.full_like(match, d), match * 0, match * 0
    for i, point in enumerate(splice_points if splice is not None else ()):
        assert splice is not None and 0 <= point <= d
        s_tokens, s_match, s_valid = (x[:, i] for x in splice)
        qs = _memory_rate(rates, local, s_match).unsqueeze(1)
        has = (
            (j >= point)
            & (j < point + s_valid.unsqueeze(1))
            & (s_match > 0).unsqueeze(1)
        )
        cont = torch.nn.functional.pad(s_tokens[:, : k - point], (point, 0))
        cont = torch.where(has, cont.to(drafts.dtype), drafts)
        # Up to the drafter's last draft, its drafts after the splice point
        # weigh for or against the splice's tokens.
        rate_s, _ = _with_drafter(
            cont, qs.expand_as(drafter), has, drafts, drafter, point, d
        )
        rate = torch.where(j < point, rate_d, torch.where(has, rate_s, 0.0))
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


def _with_drafter(
    tokens: torch.Tensor,
    rate: torch.Tensor,
    has: torch.Tensor,
    drafts: torch.Tensor,
    rate_d: torch.Tensor,
    start: int,
    d: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """`(rate, rate_d)` `[rows, K]`: the rates of a memory proposal
    (`tokens` where `has`, from position `start`) and of the drafter's
    drafts, each given the other's proposal at the positions both propose
    (`start` to the drafter's `d` drafts), as two independent experts':
    while both propose the same continuation, it is right unless both are
    wrong; at their first difference at most one is right."""
    j = torch.arange(drafts.shape[1], device=drafts.device).unsqueeze(0)
    both_propose = has & (j >= start) & (j < d)
    agree = ((tokens == drafts) & both_propose) | (j < start)
    same = (torch.cumprod(agree.to(torch.int32), 1) > 0) & (j >= start)
    split = (j == start + same.sum(dim=1, keepdim=True)) & both_propose
    both = rate_d * rate
    agreed = both / torch.clamp(both + (1 - rate_d) * (1 - rate), min=1e-6)
    differ = torch.clamp(1 - both, min=1e-6)
    split_m = rate * (1 - rate_d) / differ
    split_d = rate_d * (1 - rate) / differ
    rate = torch.where(same, agreed, torch.where(split, split_m, rate))
    rate_d = torch.where(same, agreed, torch.where(split, split_d, rate_d))
    return rate, rate_d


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
