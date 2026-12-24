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
"""Hy4-Flash DFly's token memory, against a host suffix search."""

import functools

import numpy as np
import pytest
import torch

from vllm_torchtpu.kernels import moe_dense_expert_w8
from vllm_torchtpu.models.hy_v4_flash import dfly_memory

WIDTH = 64


def _reference(
    row: list[int], anchor: int, min_n: int, max_n: int, length: int, tail=()
):
    """The continuation after the most recent earlier end (before `anchor`)
    of the longest suffix (min_n..max_n tokens) of the text up to `anchor`
    followed by `tail`."""
    text = row[: anchor + 1] + list(tail)
    for n in range(max_n, min_n - 1, -1):
        if len(text) < n:
            continue
        key = text[-n:]
        for end in range(anchor - 1, n - 2, -1):
            if row[end - n + 1 : end + 1] == key:
                valid = min(anchor - end, length)
                tokens = [row[min(end + j, WIDTH - 1)] for j in range(1, length + 1)]
                return n, tokens[:valid], valid
    return 0, [], 0


@pytest.mark.parametrize("tail", [0, 3])
@pytest.mark.parametrize("seed", range(6))
def test_lookup_finds_the_longest_most_recent_suffix(seed, tail):
    rng = np.random.default_rng(seed)
    rows, slots = 5, 7
    history = torch.full((slots + 1, WIDTH), -1, dtype=torch.int32)
    anchors, lists = [], []
    for slot in range(rows):
        n = int(rng.integers(8, WIDTH))
        # A small vocabulary repeats n-grams of every length.
        tokens = rng.integers(0, 3 + slot, size=n).tolist()
        history[slot, :n] = torch.tensor(tokens, dtype=torch.int32)
        anchors.append(n - 1)
        lists.append(tokens + [-1] * (WIDTH - n))
    # Drafts after the anchor: copied from earlier in the row, so that long
    # suffixes recur, or random.
    tails = rng.integers(0, 3, size=(rows, tail)).tolist()
    for r in range(0, rows, 2):
        if tail:
            start = int(rng.integers(0, anchors[r] - tail))
            tails[r] = lists[r][start : start + tail]
    # Each row continues its text with its own number of the tail's tokens.
    used = rng.integers(0, tail + 1, size=rows).tolist()
    tokens, match, valid = dfly_memory.lookup(
        history,
        torch.arange(rows, dtype=torch.int32),
        torch.tensor(anchors, dtype=torch.int32),
        min_n=2,
        max_n=6,
        length=5,
        tail=torch.tensor(tails, dtype=torch.int32) if tail else None,
        tail_len=torch.tensor(used, dtype=torch.int32) if tail else None,
    )
    for r in range(rows):
        n, want, count = _reference(lists[r], anchors[r], 2, 6, 5, tails[r][: used[r]])
        assert int(match[r]) == n
        assert int(valid[r]) == count
        assert tokens[r, :count].tolist() == want


def test_writes_land_by_position_and_padding_on_the_scratch_row():
    history = torch.full((4, WIDTH), -1, dtype=torch.int32)
    # Requests in slots 2 and 0: 3 tokens at 5..7, then 1 token at 9; the
    # last 2 tokens are padding.
    history = dfly_memory.write_tokens(
        history,
        torch.tensor([2, 0, 3], dtype=torch.int32),
        torch.tensor([11, 12, 13, 14, 99, 99], dtype=torch.int32),
        torch.tensor([5, 6, 7, 9, 0, 0], dtype=torch.int32),
        torch.tensor([0, 3, 4, 4], dtype=torch.int32),
        torch.tensor(2, dtype=torch.int32),
    )
    history = dfly_memory.write_bonus(
        history,
        torch.tensor([2, 0, 3], dtype=torch.int32),
        torch.tensor([8, 10, 0], dtype=torch.int32),
        torch.tensor([21, 22, 99], dtype=torch.int32),
    )
    assert history[2, 5:9].tolist() == [11, 12, 13, 21]
    assert history[0, 9:11].tolist() == [14, 22]
    assert (history[1] == -1).all()
    assert int((history[:3] == 99).sum()) == 0
    local = torch.ones(4, dfly_memory.NUM_RATES, 2)
    cleared, local = dfly_memory.clear_rows(
        history, local, torch.tensor([2, 3], dtype=torch.int32)
    )
    assert (cleared[2] == -1).all()
    assert cleared[0, 9] == 14
    assert local.sum(dim=(1, 2)).tolist() == [18.0, 18.0, 0.0, 0.0]


def _decayed(value):
    return dfly_memory.DECAY * value + (1 - dfly_memory.DECAY) * value


def _state(match, valid, memory, drafts, buckets, splice=(0, 0), at=None, spliced=None):
    """A route state row: the splice point defaults to the drafter's count."""
    at = sum(b >= 0 for b in buckets) if at is None else at
    spliced = [-1] * len(drafts) if spliced is None else spliced
    return [match, valid, *splice, at, *memory, *drafts, *buckets, *spliced]


def test_calibrate_scores_the_splice_where_the_drafts_before_it_were_right():
    cpu = torch.device("cpu")
    state = torch.tensor(
        [
            # Drafts 5, 6 right, then the splice after the first 2 (match
            # 6): right, wrong.
            _state(
                0, 0, [0] * 4, [5, 6, 0, 0], [14, 14, -1, -1], (6, 2), 2, [-1, -1, 7, 9]
            ),
            # The second draft wrong: the splice after it is not scored.
            _state(
                0, 0, [0] * 4, [5, 4, 0, 0], [14, 14, -1, -1], (6, 2), 2, [-1, -1, 7, 8]
            ),
        ],
        dtype=torch.int32,
    )
    truth = torch.tensor([[5, 6, 7, 8, 1]] * 2, dtype=torch.int32)
    rates, _, local = dfly_memory.calibrate(
        dfly_memory.initial_rates(cpu),
        dfly_memory.initial_calibration(4, cpu),
        state,
        torch.tensor([0, 1], dtype=torch.int32),
        truth,
        torch.tensor([5, 5], dtype=torch.int32),
        torch.tensor([True, True]),
        dfly_memory.initial_local_rates(2, cpu),
    )
    assert rates[6].tolist() == pytest.approx([_decayed(2.0) + 1, _decayed(4.0) + 2])
    assert (rates[:6] == dfly_memory.initial_rates(cpu)[:6]).all()
    assert local[0, 6].tolist() == [1.0, 2.0]
    assert local[1].sum() == 0


@pytest.mark.parametrize("spliced", [False, True])
def test_route_continues_the_drafts_with_the_memorys_splice(spliced):
    cpu = torch.device("cpu")
    k = 6
    drafts = torch.tensor([[1, 2, 0, 0, 0, 0]], dtype=torch.int32)
    rates = dfly_memory.initial_rates(cpu)
    rates[5] = torch.tensor([9.0, 10.0])
    splice = (
        torch.tensor([[[7, 8, 9, 3]]], dtype=torch.int32),
        torch.tensor([[5]], dtype=torch.int32),
        torch.tensor([[3]], dtype=torch.int32),
    )
    zeros = torch.zeros(1, dtype=torch.int32)
    out, state = dfly_memory.route(
        drafts,
        torch.full((1, 2), 0.97),
        torch.zeros((1, k), dtype=torch.int32),
        zeros,
        zeros,
        rates,
        dfly_memory.initial_calibration(k, cpu),
        torch.tensor([True]),
        None,
        splice if spliced else None,
        skip_below=torch.tensor(0.2),
        skipped_token=-7,
        splice_points=(2,),
    )
    if spliced:
        # Survival 0.97, 0.94, then x 0.9 for each of the 3 spliced tokens.
        assert out.tolist() == [[1, 2, 7, 8, 9, -7]]
        assert state[0, :5].tolist() == [0, 0, 5, 3, 2]
        assert state[0, -k:].tolist() == [-1, -1, 7, 8, 9, -1]
    else:
        assert out.tolist() == [[1, 2, -7, -7, -7, -7]]


@pytest.mark.parametrize("point", [2, 4])
def test_route_splices_where_the_continuation_runs_furthest(point):
    """Drafts sure for 2 positions, then not: the splice after 2 drafts
    (match 6, 4 tokens) beats the drafter's; with only a splice after all 4,
    the drafter's own drafts come first."""
    cpu = torch.device("cpu")
    k = 6
    drafts = torch.tensor([[1, 2, 3, 4, 0, 0]], dtype=torch.int32)
    rates = dfly_memory.initial_rates(cpu)
    rates[6] = torch.tensor([9.0, 10.0])
    first = point == 2
    splice = (
        torch.tensor([[[7, 8, 9, 10], [11, 12, 0, 0]]], dtype=torch.int32),
        torch.tensor([[6 if first else 0, 0 if first else 6]], dtype=torch.int32),
        torch.tensor([[4 if first else 0, 0 if first else 2]], dtype=torch.int32),
    )
    zeros = torch.zeros(1, dtype=torch.int32)
    out, state = dfly_memory.route(
        drafts,
        torch.tensor([[0.97, 0.97, 0.3, 0.3]]),
        torch.zeros((1, k), dtype=torch.int32),
        zeros,
        zeros,
        rates,
        dfly_memory.initial_calibration(k, cpu),
        torch.tensor([True]),
        None,
        splice,
        skip_below=torch.tensor(0.01),
        skipped_token=-7,
        splice_points=(2, 4),
    )
    if first:
        assert out.tolist() == [[1, 2, 7, 8, 9, 10]]
        assert state[0, :5].tolist() == [0, 0, 6, 4, 2]
    else:
        # 0.97, 0.94, then ~0.26 and 0.07: the splice after them, x 0.9 per
        # token, still adds to the drafter's.
        assert out.tolist() == [[1, 2, 3, 4, 11, 12]]
        assert state[0, :5].tolist() == [0, 0, 6, 2, 4]
    # The drafter's own drafts stay scored, whichever splice is taken.
    assert state[0, 5 + k : 5 + 2 * k].tolist() == [1, 2, 3, 4, 0, 0]


def test_splice_points_end_at_the_drafters_last_draft():
    assert dfly_memory.splice_points(7, 13, 8) == (3, 5, 7)
    assert dfly_memory.splice_points(2, 13, 8) == (1, 2)
    # The drafter fills the window, or its drafts a whole suffix.
    assert dfly_memory.splice_points(7, 7, 8) == ()
    assert dfly_memory.splice_points(8, 13, 8) == ()


def test_calibrate_scores_both_routes_against_the_committed_tokens():
    cpu = torch.device("cpu")
    rates = dfly_memory.initial_rates(cpu)
    calibration = dfly_memory.initial_calibration(3, cpu)
    state = torch.tensor(
        [
            # Memory match 4 (3 valid) right twice, then wrong; the drafter
            # (buckets 14, 10, 3) right once, then wrong.
            _state(4, 3, [5, 6, 9], [5, 8, 8], [14, 10, 3]),
            # Memory match 8 right on both committed tokens (no failure
            # seen); the drafter proposed 2 drafts, both right.
            _state(8, 3, [7, 1, 0], [7, 1, -1], [12, 12, -1]),
            # No memory match; not verified this step.
            _state(0, 0, [0, 0, 0], [3, 3, 3], [5, 5, 5]),
        ],
        dtype=torch.int32,
    )
    truth = torch.tensor([[5, 6, 7, -1], [7, 1, -1, -1], [3, -1, -1, -1]])
    rates, calibration, local = dfly_memory.calibrate(
        rates,
        calibration,
        state,
        torch.tensor([0, 1, 2], dtype=torch.int32),
        truth.to(torch.int32),
        torch.tensor([3, 2, 1], dtype=torch.int32),
        torch.tensor([True, True, False]),
        dfly_memory.initial_local_rates(3, cpu),
    )
    # Each request's own memory outcomes, undecayed.
    assert local[0, 4].tolist() == [2.0, 3.0]
    assert local[1, 8].tolist() == [2.0, 2.0]
    assert local.sum() == 9.0
    assert rates[4].tolist() == pytest.approx([_decayed(2.0) + 2, _decayed(4.0) + 3])
    assert rates[8].tolist() == pytest.approx([_decayed(2.0) + 2, _decayed(4.0) + 2])
    assert rates[0].tolist() == [2.0, 4.0]
    prior = dfly_memory.initial_calibration(3, cpu)
    one = float(prior[0, 14, 0])
    assert calibration[0, 14].tolist() == pytest.approx(
        [_decayed(one) + 1, _decayed(4.0) + 1]
    )
    ten = float(prior[1, 10, 0])
    assert calibration[1, 10].tolist() == pytest.approx(
        [_decayed(ten), _decayed(4.0) + 1]
    )
    twelve = float(prior[0, 12, 0])
    assert calibration[0, 12].tolist() == pytest.approx(
        [_decayed(twelve) + 1, _decayed(4.0) + 1]
    )
    changed = (calibration != prior).any(dim=-1).nonzero().tolist()
    assert changed == [[0, 12], [0, 14], [1, 10], [1, 12]]


def _route_two_rows(local=None):
    """`route` of a confident drafter's row without a match and an unsure
    one's against a memory match of 5 (a shared rate of 0.9)."""
    cpu = torch.device("cpu")
    drafts = torch.tensor([[1, 2, 0, 0], [5, 6, 0, 0]], dtype=torch.int32)
    probs = torch.tensor([[0.9, 0.9], [0.3, 0.3]])
    tokens = torch.tensor([[7, 7, 7, 7], [8, 9, 10, 11]], dtype=torch.int32)
    rates = dfly_memory.initial_rates(cpu)
    rates[5] = torch.tensor([9.0, 10.0])
    return dfly_memory.route(
        drafts,
        probs,
        tokens,
        torch.tensor([0, 5], dtype=torch.int32),
        torch.tensor([0, 3], dtype=torch.int32),
        rates,
        dfly_memory.initial_calibration(4, cpu),
        torch.tensor([True, True]),
        local,
        skip_below=torch.tensor(0.2),
        skipped_token=-7,
    )


@pytest.mark.parametrize("own", [(0.0, 40.0), (40.0, 40.0)])
def test_route_trusts_each_requests_own_memory_outcomes(own):
    local = dfly_memory.initial_local_rates(2, torch.device("cpu"))
    local[1, 5] = torch.tensor(own)
    out, _ = _route_two_rows(local)
    if own[0] == 0:
        # Its memory never right: (0.9 * 8 + 0) / (8 + 40) = 0.15, and the
        # drafter's 0.28 wins.
        assert out[1].tolist() == [5, -7, -7, -7]
    else:
        assert out[1].tolist() == [8, 9, 10, -7]


def test_route_takes_the_longer_expected_run_and_skips_unlikely_drafts():
    out, state = _route_two_rows()
    # Row 0 has no match: the drafter's 2 drafts (bucket 14, ~0.91 each),
    # the rest skipped. Row 1's memory (0.9, 0.81, 0.73 over 3 valid tokens)
    # beats the drafter's 0.28 + 0.08.
    assert out.tolist() == [[1, 2, -7, -7], [8, 9, 10, -7]]
    assert state.tolist() == [
        _state(0, 0, [7, 7, 7, 7], [1, 2, 0, 0], [14, 14, -1, -1]),
        _state(5, 3, [8, 9, 10, 11], [5, 6, 0, 0], [4, 4, -1, -1]),
    ]


def test_calibration_moves_survival_off_the_softmax():
    cpu = torch.device("cpu")
    calibration = dfly_memory.initial_calibration(2, cpu)
    # Drafts of bucket 14 at the second position were never accepted.
    calibration[1, 14] = torch.tensor([0.0, 100.0])
    rates = calibration[:2, 14, 0] / calibration[:2, 14, 1]
    got = dfly_memory.calibrated(calibration, torch.tensor([[0.9, 0.9]]))
    assert got[0].tolist() == pytest.approx([float(rates[0]), 0.0])


def test_slot_table_reuses_rows_of_finished_requests():
    table = dfly_memory.SlotTable(2)
    assert table.rows({"a", "b"}, ["a", "b"]) == ([0, 1], [0, 1])
    assert table.rows({"b", "c"}, ["c", "b"]) == ([0, 1], [0])


@pytest.mark.parametrize("first", [8, 1])
def test_route_weighs_each_route_by_where_the_other_differs(first):
    cpu = torch.device("cpu")
    k = 8
    drafts = torch.nn.functional.pad(torch.tensor([[1, 2, 3, 4]]), (0, k - 4))
    probs = torch.full((1, 4), 0.97)
    # The memory proposes 8 tokens at a 0.9 rate, after a first token that
    # matches the confident drafter's or not.
    tokens = torch.tensor([[first, 2, 3, 4, 5, 6, 7, 9]], dtype=torch.int32)
    rates = dfly_memory.initial_rates(cpu)
    rates[5] = torch.tensor([9.0, 10.0])
    out, _ = dfly_memory.route(
        drafts.to(torch.int32),
        probs,
        tokens,
        torch.tensor([5], dtype=torch.int32),
        torch.tensor([8], dtype=torch.int32),
        rates,
        dfly_memory.initial_calibration(k, cpu),
        torch.tensor([True]),
        skip_below=torch.tensor(0.2),
        skipped_token=-7,
    )
    if first == 8:
        # At most one of two different first tokens is right: the
        # drafter's (0.97 against 0.9) more likely, and its 4 drafts win.
        assert out.tolist() == [[1, 2, 3, 4, -7, -7, -7, -7]]
    else:
        # Agreeing on 4 tokens, the memory's 8 outlast the drafter's 4.
        assert out[0, :5].tolist() == [1, 2, 3, 4, 5]


@pytest.mark.tpu_test
@pytest.mark.parametrize("tails", [0, 7])
def test_sparse_core_lookup_matches_the_tensor_core_one(device, tails):
    from torch_tpu._internal import compile as tpu_compile

    from vllm_torchtpu.kernels.hy_v4_flash import token_memory_sc
    from vllm_torchtpu.kernels.sparse_core.support import get_sparse_core_info

    if get_sparse_core_info() is None:
        pytest.skip("needs a SparseCore")
    gen = torch.Generator().manual_seed(0)
    slots, width = 9, token_memory_sc.CHUNK
    history = torch.randint(0, 4, (slots + 1, width), generator=gen, dtype=torch.int32)
    lengths = torch.tensor([1, 3, 40, 700, 2048, 1500, 9, 2, 300])
    for slot, n in enumerate(lengths.tolist()):
        history[slot, n:] = -1
    row_slots = torch.tensor([4, 0, 8, 2, 3, 1], dtype=torch.int32)
    anchor = lengths[row_slots.long()] - 1
    tail = tail_len = None
    if tails:
        tail = torch.randint(0, 4, (row_slots.shape[0], tails), generator=gen)
        # Copied from earlier in the longer rows, so that long suffixes recur.
        tail[2:5] = history[row_slots[2:5].long(), 10 : 10 + tails]
        tail = tail.to(device)
        tail_len = torch.tensor([7, 3, 7, 5, 0, 7], dtype=torch.int32).to(device)
    length = 13 - tails
    sc_op = dfly_memory.sc_lookup_op(2, 8, length, tails)

    def search(history, row_slots, anchor, op):
        return dfly_memory.lookup(
            history,
            row_slots,
            anchor,
            min_n=2,
            max_n=8,
            length=length,
            sc_op=op,
            tail=tail,
            tail_len=tail_len,
        )

    # The drafter's program traces the search: so does this.
    compiled = torch.compile(
        functools.partial(search, op=sc_op),
        fullgraph=True,
        dynamic=False,
        backend=tpu_compile.TpuBackend(),
    )
    inputs = (history.to(device), row_slots.to(device), anchor.to(device))
    got, want = compiled(*inputs), search(*inputs, op=None)
    match, valid = want[1].cpu(), want[2].cpu()
    assert got[1].cpu().tolist() == match.tolist()
    assert got[2].cpu().tolist() == valid.tolist()
    for r, count in enumerate(valid.tolist()):
        assert got[0][r, :count].cpu().tolist() == want[0][r, :count].cpu().tolist()


# One request: 1.84 tokens a 6.6 ms step, a threshold of 0.014. Eight: 14.7
# tokens a 12.2 ms step, 0.06. Sixteen: 80 verify rows, more than the MoE
# kernel runs densely, so every draft is verified.
@pytest.mark.parametrize(("requests", "kept"), [(1, 4), (8, 3), (16, 4)])
def test_adaptive_skipping_keeps_fewer_drafts_in_fuller_steps(requests, kept):
    cpu = torch.device("cpu")
    k = 4
    calibration = dfly_memory.initial_calibration(k, cpu)
    # Bucket 7's midpoint is 0.47: survivals 0.47, 0.22, 0.10, 0.05.
    probs = torch.full((requests, k), 7.5 / dfly_memory.NUM_BUCKETS)
    drafts = torch.arange(1, k + 1, dtype=torch.int32).expand(requests, k)
    zeros = torch.zeros(requests, dtype=torch.int32)
    out, _ = dfly_memory.route(
        drafts.contiguous(),
        probs,
        torch.zeros((requests, k), dtype=torch.int32),
        zeros,
        zeros,
        dfly_memory.initial_rates(cpu),
        calibration,
        torch.ones(requests, dtype=torch.bool),
        skip_below=torch.tensor(0.0),
        skipped_token=-7,
    )
    assert (requests * (1 + k) > moe_dense_expert_w8.GATHER_ROWS) == (requests == 16)
    assert out[0].tolist() == [1, 2, 3, 4][:kept] + [-7] * (k - kept)


def test_tree_branch_keeps_the_branch_while_it_survives_the_cut():
    """The second path holds the chain's drafts before the branch's depth,
    then the branch while its survival (chain reach times the runner-up's
    chance, then the branch's later chances) stays at the cut; nothing where
    the routed chain doesn't verify that depth."""
    skip = 99
    probs = torch.tensor([[0.9, 0.5, 0.9, 0.9], [0.9, 0.9, 0.9, 0.9]])
    drafts = torch.tensor([[1, 2, 3, 4, skip], [1, 2, skip, skip, skip]])
    # Row 0 branches at depth 2 (runner-up chance 0.45); row 1 at depth 4,
    # past the 2 drafts it verifies.
    branch = torch.tensor([[0, 20, 21, 22], [0, 0, 0, 40]])
    branch_probs = torch.tensor([[0.0, 0.45, 0.8, 0.8], [0.0, 0.0, 0.0, 0.9]])
    best = torch.tensor([1, 3])

    depth, path = dfly_memory.tree_branch(
        drafts, probs, branch, branch_probs, best,
        cut=torch.tensor(0.2), skipped_token=skip,
    )  # fmt: skip

    # Row 0: draft 1, then 20 (0.9 * 0.45 = 0.405), 21 (0.324), 22 (0.259).
    assert depth.tolist() == [2, 0]
    assert path[0].tolist() == [1, 20, 21, 22, skip]
    assert path[1].tolist() == [skip] * 5
    _, path = dfly_memory.tree_branch(
        drafts, probs, branch, branch_probs, best,
        cut=torch.tensor(0.3), skipped_token=skip,
    )  # fmt: skip
    assert path[0].tolist() == [1, 20, 21, skip, skip]


def test_tree_branch_verifies_a_path_only_where_it_pays_for_its_cost():
    """With costs, a branch draft needs a survival of the chain's expected
    tokens `T` times the per-draft cost, and the path needs its drafts'
    survivals beyond that to add up to `T` times the fixed cost plus the
    cost per 1,024 tokens of context."""
    skip = 99
    probs = torch.tensor([[0.9, 0.5, 0.9, 0.9]] * 2)
    drafts = torch.tensor([[1, 2, 3, 4, skip]] * 2)
    branch = torch.tensor([[0, 20, 21, 22]] * 2)
    branch_probs = torch.tensor([[0.0, 0.45, 0.8, 0.8]] * 2)
    best = torch.tensor([1, 1])
    context = torch.tensor([1024, 4096])

    def gate(fixed, per_1k, per_draft):
        return dfly_memory.tree_branch(
            drafts, probs, branch, branch_probs, best,
            cut=torch.tensor(0.2), skipped_token=skip,
            cost=torch.tensor([fixed, per_1k, per_draft]), context=context,
        )  # fmt: skip

    # T = 1 + 0.9 + 0.45 + 0.405 + 0.3645 = 3.12; the branch's survivals are
    # 0.405, 0.324 and 0.259.
    depth, path = gate(0.0, 0.0, 0.0)
    assert depth.tolist() == [2, 2]
    assert path[0].tolist() == [1, 20, 21, 22, skip]
    # A draft costs 0.1 T = 0.312: 22 (0.259) goes.
    depth, path = gate(0.0, 0.0, 0.1)
    assert depth.tolist() == [2, 2]
    assert path[0].tolist() == [1, 20, 21, skip, skip]
    # The drafts add 0.988: a fixed 0.1 T (0.312) pays, 0.4 T (1.25) doesn't.
    assert gate(0.1, 0.0, 0.0)[0].tolist() == [2, 2]
    depth, path = gate(0.4, 0.0, 0.0)
    assert depth.tolist() == [0, 0]
    assert path.tolist() == [[skip] * 5] * 2
    # 0.1 per 1,024 tokens: 0.1 T at 1,024 tokens pays, 0.4 T at 4,096 doesn't.
    assert gate(0.0, 0.1, 0.0)[0].tolist() == [2, 0]
