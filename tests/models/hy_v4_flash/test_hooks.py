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
"""Hy4-Flash runner hooks: where each token's older Engram ids are, and
the compile cache key."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from vllm_torchtpu.compilation import tpu_compiler
from vllm_torchtpu.models.hy_v4_flash.hooks import engram_sources, register_cache_key


def _runner(token_ids, start, query_start_loc, positions):
    return SimpleNamespace(
        input_batch=SimpleNamespace(
            num_reqs=token_ids.shape[0], token_ids_cpu=token_ids
        ),
        chunk_start_index=start,
        query_start_loc_np=np.array(query_start_loc, dtype=np.int32),
        positions_np=np.array(positions, dtype=np.int64),
    )


def test_sources_give_each_token_its_older_ids():
    """Four requests; the chunk starts at row 1: a 3-token prefill
    continuation of row 1 (positions 4..6), a decode of row 2 (position 1),
    then row 3 unscheduled and 2 padding tokens. The device ids are those
    of `input_ids` and of each request's lookback."""
    from vllm_torchtpu.models.hy_v4_flash.model import engram_older_ids

    token_ids = np.arange(4 * 10, dtype=np.int64).reshape(4, 10) + 100
    runner = _runner(token_ids, 1, [0, 3, 4, 4, 4], [4, 5, 6, 1, 0, 0, 0, 0])
    max_tokens, num_tokens = 8, 6
    staging = np.full((max_tokens + 4, 3), 99, dtype=np.int32)

    engram_sources(runner, num_tokens, max_tokens, staging)

    np.testing.assert_array_equal(staging[:num_tokens, 2], [1, 1, 1, 1, 0, 0])
    input_ids = torch.tensor([114, 115, 116, 121, 0, 0])
    older = engram_older_ids(
        input_ids,
        torch.from_numpy(staging[:num_tokens, :2]),
        torch.from_numpy(staging[max_tokens:, :2]),
    )
    np.testing.assert_array_equal(
        older.numpy(),
        [[113, 112], [114, 113], [115, 114], [120, -1], [-1, -1], [-1, -1]],
    )


def test_sources_without_chunk_are_dead():
    token_ids = np.zeros((1, 1), dtype=np.int64)
    runner = _runner(token_ids, None, [0], [])
    runner.input_batch.num_reqs = 0
    staging = np.ones((4 + 2, 3), dtype=np.int32)
    engram_sources(runner, 4, 4, staging)
    assert not staging[:4, 2].any() and (staging[:4, :2] == -1).all()
    assert (staging[4:, :2] == -1).all()


def test_cache_key_covers_the_parameter_banks(monkeypatch):
    monkeypatch.setattr(tpu_compiler, "_MODEL_CACHE_KEY_PATHS", {})
    monkeypatch.setattr(tpu_compiler, "_MODEL_ENV_FACTORS", {})
    monkeypatch.setattr(tpu_compiler, "_COMPILE_HASH_COMPUTED", False)
    register_cache_key()
    # Again, as each runner does: a no-op.
    register_cache_key()
    assert tpu_compiler._MODEL_CACHE_KEY_PATHS == {
        "hy_v4_flash": ("vllm_torchtpu/models/hy_v4_flash/param_bank.py",)
    }


@pytest.mark.parametrize(
    "device", ["cpu", pytest.param("tpu", marks=pytest.mark.tpu_test)]
)
@pytest.mark.parametrize("accepted", [0, 1, 2])
def test_verify_windows_carry_the_ids_before_the_next_chunk(
    monkeypatch, accepted, device
):
    """Request a verifies [t5, d1, d2] at positions 5..7 after a lookback
    [t4, t3]; its next window starts `accepted + 1` later, after ids the
    host does not have yet. b's prompt ends with a 2-token chunk: the carry
    reproduces the host's ids. c's 4-token chunk is longer than a window:
    its next lookback is the host's."""
    from vllm_torchtpu.models.hy_v4_flash import hooks

    if device == "cpu":
        monkeypatch.setattr(hooks, "_carry", hooks._carry.__wrapped__)
        monkeypatch.setattr(hooks, "_window_ids", hooks._window_ids.__wrapped__)
    max_tokens, rows, orders = 12, 3, 2
    t = {i: 100 + i for i in range(10)}
    d1, d2 = 201, 202
    windows = hooks.VerifyWindows(width=3, num_rows=rows)
    batch = SimpleNamespace(num_reqs=3, req_ids=["a", "b", "c"])

    def runner(query_start_loc, positions, pre):
        return SimpleNamespace(
            input_batch=batch,
            chunk_start_index=0,
            query_start_loc_np=np.array(query_start_loc, dtype=np.int32),
            positions_np=np.array(positions + [0] * (12 - len(positions))),
            _pre_async_results=pre,
        )

    def staged(lookbacks):
        inputs = torch.zeros((max_tokens + rows, orders + 1), dtype=torch.int32)
        inputs[max_tokens:, :orders] = torch.tensor(lookbacks, dtype=torch.int32)
        return inputs.to(device)

    # Step 1: a's window at 5..7, b's chunk at 2..3, c's at 0..3.
    windows.step(
        runner([0, 3, 5, 9], [5, 6, 7, 2, 3, 0, 1, 2, 3], None),
        staged([[t[4], t[3]], [t[1], t[0]], [-1, -1]]),
        max_tokens,
        torch.tensor([t[5], d1, d2, 50, 51, 60, 61, 62, 63, 0, 0, 0]).to(device),
    )
    # Step 2: the host, a step behind, positions a's window as if it kept
    # every draft and stages what it has; b and c start their windows.
    pre = SimpleNamespace(
        spec_decode_num_rejected_tokens=torch.tensor(
            [7, 2 - accepted, 0, 7], dtype=torch.int32
        ).to(device),
        req_id_to_index_copy={"a": 1, "b": 2, "c": 3},
    )
    inputs = staged([[-5, -5], [-5, -5], [63, 62]])
    windows.step(
        runner([0, 3, 6, 9], [8, 9, 10, 4, 5, 6, 4, 5, 6], pre),
        inputs,
        max_tokens,
        torch.zeros(12, dtype=torch.int32).to(device),
    )

    want = {0: [t[5], t[4]], 1: [d1, t[5]], 2: [d2, d1]}[accepted]
    assert inputs[max_tokens:, :orders].cpu().tolist() == [want, [51, 50], [63, 62]]
