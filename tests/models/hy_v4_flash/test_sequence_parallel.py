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
"""When Hy4-Flash splits its iHC streams and where block outputs go."""

import pytest
import torch

from vllm_torchtpu.models.hy_v4_flash import sequence_parallel


class _Ring:
    """The Pallas all-reduce's row ops, recording their calls."""

    def __init__(self):
        self.calls = []

    def splits_rows(self, rows, cols):
        return rows % 256 == 0

    def reduce_scatter(self, x):
        self.calls.append("scatter")
        return x[: x.shape[0] // 8]

    def all_gather(self, x):
        self.calls.append("gather")
        return x.repeat(8, 1)

    def all_gather_with(self, x, rider):
        self.calls.append("gather with rider")
        return x.repeat(8, 1), rider.repeat(8, 1)

    def take_rows(self, x):
        self.calls.append("take")
        return x[: x.shape[0] // 8]


@pytest.fixture
def ring(monkeypatch):
    ring = _Ring()
    monkeypatch.setattr(sequence_parallel, "installed_pallas_all_reduce", lambda: ring)
    monkeypatch.setattr(
        sequence_parallel.shape_variants, "can_branch_on_token_count", lambda: True
    )
    return ring


@pytest.mark.parametrize(
    ("switch", "tokens", "want"),
    [("1", 512, True), ("1", 1024, True), ("1", 256, False), ("1", 640, False)]
    + [("0", 1024, False)],
)
def test_steps_of_512_tokens_or_more_split_where_the_ring_splits_rows(
    ring, monkeypatch, switch, tokens, want
):
    monkeypatch.setenv("TPU_HY4_SEQUENCE_PARALLEL", switch)
    assert sequence_parallel.enabled(tokens, 3072) is want


def test_split_streams_reduce_scatter_and_gather(ring, monkeypatch):
    reduced = []
    monkeypatch.setattr(
        sequence_parallel,
        "tensor_model_parallel_all_reduce",
        lambda t: reduced.append(t) or t,
    )
    x = torch.ones(1024, 16)
    # Unsplit: block outputs are all-reduced, the rest stays as it is.
    assert sequence_parallel.reduce(x) is x and len(reduced) == 1
    assert sequence_parallel.gather(x) is x and sequence_parallel.take(x) is x
    with sequence_parallel.rows(True):
        assert sequence_parallel.active()
        assert sequence_parallel.take(x).shape == (128, 16)
        assert sequence_parallel.reduce(x).shape == (128, 16)
        assert sequence_parallel.gather(x[:128]).shape == (1024, 16)
    assert not sequence_parallel.active()
    assert ring.calls == ["take", "scatter", "gather"] and len(reduced) == 1


def test_the_rows_gather_carries_a_rider_in_one_collective(ring):
    x, rider = torch.ones(128, 16), torch.zeros(128, 128, dtype=torch.int32)
    assert sequence_parallel.gather_with(x, rider) == (x, rider)
    with sequence_parallel.rows(True):
        rows, routing = sequence_parallel.gather_with(x, rider)
    assert rows.shape == (1024, 16) and routing.shape == (1024, 128)
    assert ring.calls == ["gather with rider"]
