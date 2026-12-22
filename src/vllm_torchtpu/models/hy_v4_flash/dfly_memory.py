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
by expected accepted length. The memory's acceptance rate per match length
is learned online from the verify outcomes (`calibrate`): a draft's survival
is `rate ** k`, the drafter's the product of its softmax probabilities.

The last row of `history` is a scratch row for padding rows and tokens.
"""

from __future__ import annotations

import torch

# Match lengths the rates are kept for (index = n; 0 is unused).
NUM_RATES = 9
# Weight of the past in the rates' running sums, per step with outcomes.
DECAY = 0.995
# Prior per match length: (accepted, trials), a rate of 0.5 over 4 trials.
PRIOR = (2.0, 4.0)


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


def clear_rows(history: torch.Tensor, slots: torch.Tensor) -> torch.Tensor:
    """`history` with rows `slots` (`[n]`, the scratch row for none) at -1."""
    cleared = torch.zeros(history.shape[0], dtype=torch.bool, device=history.device)
    cleared = cleared.index_put(
        (slots.to(torch.int64),), torch.ones_like(slots, dtype=torch.bool)
    )
    return torch.where(cleared.unsqueeze(1), -1, history)


def lookup(
    history: torch.Tensor,
    row_slots: torch.Tensor,
    anchor: torch.Tensor,
    *,
    min_n: int,
    max_n: int,
    length: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """`(tokens [rows, length], match [rows], valid [rows])`: the
    continuation of the most recent earlier occurrence of the longest suffix
    (`min_n..max_n` tokens) ending at each row's anchor, its match length (0:
    none) and how many of its tokens are committed ones."""
    h = history[row_slots]  # [rows, L]
    rows, width = h.shape
    a = torch.clamp(anchor.to(torch.int64), 0, width - 1).reshape(rows, 1)
    e = torch.arange(width, device=h.device).unsqueeze(0)  # candidate ends
    run = (e < a) & (h >= 0)
    score = torch.zeros((rows, width), dtype=torch.int32, device=h.device)
    for k in range(max_n):
        want = h.gather(1, torch.clamp(a - k, min=0))  # [rows, 1]
        shifted = torch.nn.functional.pad(h, (k, 0), value=-1)[:, :width]
        run = run & (shifted == want) & (a >= k)
        score = score + run.to(torch.int32)
    key = torch.where(score >= min_n, score.to(torch.int64) * width + e, -1)
    best = key.max(dim=1).values
    match = torch.where(best >= 0, best // width, 0).to(torch.int32)
    end = torch.where(best >= 0, best % width, 0).unsqueeze(1)
    j = torch.arange(1, length + 1, device=h.device).unsqueeze(0)
    tokens = h.gather(1, torch.clamp(end + j, max=width - 1))
    valid = torch.where(match > 0, torch.clamp(a - end, 0, length)[:, 0], 0)
    return tokens, match, valid.to(torch.int32)


def calibrate(
    rates: torch.Tensor,
    route_state: torch.Tensor,
    row_slots: torch.Tensor,
    accepted: torch.Tensor,
    verified: torch.Tensor,
) -> torch.Tensor:
    """`rates` after the rows' verify outcomes: for each `verified` row whose
    last drafts came from the memory (`route_state[slot] = (match, live
    drafts)`), a geometric trial per accepted draft and one for the
    rejection."""
    match = route_state[row_slots, 0].to(torch.int64)
    live = route_state[row_slots, 1]
    took = torch.minimum(accepted, live).to(torch.float32)
    trials = took + (accepted < live).to(torch.float32)
    use = (verified & (match > 0)).to(torch.float32)
    sums = torch.stack([took * use, trials * use], dim=1)
    index = torch.clamp(match, max=NUM_RATES - 1)
    added = torch.zeros_like(rates).index_add(0, index, sums)
    any_new = (added[:, 1] > 0).unsqueeze(1)
    prior = torch.tensor(PRIOR, dtype=rates.dtype, device=rates.device)
    decayed = DECAY * rates + (1 - DECAY) * prior
    return torch.where(any_new, decayed + added, rates)


def route(
    drafts: torch.Tensor,
    probs: torch.Tensor,
    tokens: torch.Tensor,
    match: torch.Tensor,
    valid: torch.Tensor,
    rates: torch.Tensor,
    *,
    skip_below: torch.Tensor,
    skipped_token: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """`(drafts [rows, K], match used [rows], live drafts [rows])`.

    `drafts` `[rows, K]` holds the drafter's first `D = probs.shape[1]`
    drafts, `probs` `[rows, D]` their probabilities; `tokens`, `match` and
    `valid` are `lookup`'s. Each row takes the route with the longer expected
    accepted length, and the drafts whose survival is below `skip_below`
    become `skipped_token`."""
    rows, k = drafts.shape
    d = probs.shape[1]
    device = drafts.device
    survival_d = torch.cumprod(probs.float(), dim=1)
    if d < k:
        survival_d = torch.nn.functional.pad(survival_d, (0, k - d))
    rate = rates[:, 0] / rates[:, 1]
    q = rate[torch.clamp(match.to(torch.int64), max=NUM_RATES - 1)].unsqueeze(1)
    j = torch.arange(1, k + 1, device=device).unsqueeze(0)
    survival_m = torch.where(j <= valid.unsqueeze(1), q**j, 0.0)
    memory = (match > 0) & (survival_m.sum(1) > survival_d.sum(1))
    out = torch.where(memory.unsqueeze(1), tokens[:, :k].to(drafts.dtype), drafts)
    survival = torch.where(memory.unsqueeze(1), survival_m, survival_d)
    keep = survival >= skip_below
    out = torch.where(keep, out, skipped_token)
    live = keep.sum(dim=1, dtype=torch.int32)
    return out, torch.where(memory, match, 0), live
