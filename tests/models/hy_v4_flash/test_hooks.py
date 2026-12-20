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
