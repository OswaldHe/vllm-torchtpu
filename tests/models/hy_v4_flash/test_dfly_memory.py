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

import numpy as np
import pytest
import torch

from vllm_torchtpu.models.hy_v4_flash import dfly_memory

WIDTH = 64


def _reference(row: list[int], anchor: int, min_n: int, max_n: int, length: int):
    """The continuation after the most recent earlier end of the longest
    suffix (min_n..max_n tokens) ending at `anchor`."""
    for n in range(max_n, min_n - 1, -1):
        if anchor + 1 < n:
            continue
        key = row[anchor - n + 1 : anchor + 1]
        for end in range(anchor - 1, n - 2, -1):
            if row[end - n + 1 : end + 1] == key:
                valid = min(anchor - end, length)
                tokens = [row[min(end + j, WIDTH - 1)] for j in range(1, length + 1)]
                return n, tokens[:valid], valid
    return 0, [], 0


@pytest.mark.parametrize("seed", range(6))
def test_lookup_finds_the_longest_most_recent_suffix(seed):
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
    tokens, match, valid = dfly_memory.lookup(
        history,
        torch.arange(rows, dtype=torch.int32),
        torch.tensor(anchors, dtype=torch.int32),
        min_n=2,
        max_n=6,
        length=5,
    )
    for r in range(rows):
        n, want, count = _reference(lists[r], anchors[r], 2, 6, 5)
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
    cleared = dfly_memory.clear_rows(history, torch.tensor([2, 3], dtype=torch.int32))
    assert (cleared[2] == -1).all()
    assert cleared[0, 9] == 14


def test_calibrate_counts_geometric_trials_of_memory_rows():
    rates = dfly_memory.initial_rates(torch.device("cpu"))
    # Slot 0 took the memory at match 4 with 5 live drafts, slot 1 the
    # drafter, slot 2 the memory at match 8 with 3 live drafts.
    state = torch.tensor([[4, 5], [0, 5], [8, 3], [0, 0]], dtype=torch.int32)
    out = dfly_memory.calibrate(
        rates,
        state,
        torch.tensor([0, 1, 2], dtype=torch.int32),
        torch.tensor([2, 5, 3], dtype=torch.int32),
        torch.tensor([True, True, True]),
    )
    decayed = dfly_memory.DECAY * 2.0 + (1 - dfly_memory.DECAY) * 2.0
    # Match 4: 2 accepted, then a rejection. Match 8: all 3 accepted.
    assert out[4].tolist() == pytest.approx(
        [decayed + 2, 4 * dfly_memory.DECAY + 4 * (1 - dfly_memory.DECAY) + 3]
    )
    assert out[8].tolist() == pytest.approx([decayed + 3, 4.0 + 3])
    assert out[0].tolist() == [2.0, 4.0]


def test_route_takes_the_longer_expected_run_and_skips_unlikely_drafts():
    k = 4
    drafts = torch.tensor([[1, 2, 0, 0], [5, 6, 0, 0]], dtype=torch.int32)
    probs = torch.tensor([[0.9, 0.9], [0.3, 0.3]])
    tokens = torch.tensor([[7, 7, 7, 7], [8, 9, 10, 11]], dtype=torch.int32)
    rates = dfly_memory.initial_rates(torch.device("cpu"))
    rates[5] = torch.tensor([9.0, 10.0])
    out, used, live = dfly_memory.route(
        drafts,
        probs,
        tokens,
        torch.tensor([0, 5], dtype=torch.int32),
        torch.tensor([0, 3], dtype=torch.int32),
        rates,
        skip_below=torch.tensor(0.2),
        skipped_token=-7,
    )
    # Row 0 has no match: the drafter's 2 drafts, the rest skipped. Row 1's
    # memory (0.9, 0.81, 0.73 over 3 valid tokens) beats 0.3 + 0.09.
    assert out.tolist() == [[1, 2, -7, -7], [8, 9, 10, -7]]
    assert used.tolist() == [0, 5]
    assert live.tolist() == [2, 3]
    assert out.shape == (2, k)


def test_slot_table_reuses_rows_of_finished_requests():
    table = dfly_memory.SlotTable(2)
    assert table.rows({"a", "b"}, ["a", "b"]) == ([0, 1], [0, 1])
    assert table.rows({"b", "c"}, ["c", "b"]) == ([0, 1], [0])
