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
"""Hy4-Flash runner hooks: the Engram token history of a chunk and the
compile cache key."""

from types import SimpleNamespace

import numpy as np

from vllm_torchtpu.compilation import tpu_compiler
from vllm_torchtpu.models.hy_v4_flash.hooks import HYV4FlashHooks, register_cache_key


def test_history_maps_chunk_rows_and_positions():
    # Four requests in the batch; the chunk starts at row 1 and schedules a
    # 3-token prefill continuation of row 1 (positions 4..6) and a decode of
    # row 2 (position 1); row 3 is not in this chunk.
    token_ids = np.arange(4 * 10, dtype=np.int64).reshape(4, 10) + 100
    runner = SimpleNamespace(
        input_batch=SimpleNamespace(num_reqs=4, token_ids_cpu=token_ids),
        chunk_start_index=1,
        query_start_loc_np=np.array([0, 3, 4, 4, 4], dtype=np.int32),
        positions_np=np.array([4, 5, 6, 1, 0, 0, 0, 0], dtype=np.int64),
    )
    # Positions p-1 and p-2: the id at p may still be in flight.
    history, live = HYV4FlashHooks._history(runner, num_tokens=6, max_ngram=3)
    assert history is not None
    np.testing.assert_array_equal(
        history,
        [
            [113, 112],
            [114, 113],
            [115, 114],
            [120, -1],
            [-1, -1],
            [-1, -1],
        ],
    )
    np.testing.assert_array_equal(live, [True, True, True, True, False, False])


def test_history_without_chunk_is_dead():
    runner = SimpleNamespace(
        input_batch=SimpleNamespace(num_reqs=0, token_ids_cpu=np.zeros((1, 1))),
        chunk_start_index=None,
    )
    history, live = HYV4FlashHooks._history(runner, num_tokens=4, max_ngram=3)
    assert history is None and not live.any()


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
