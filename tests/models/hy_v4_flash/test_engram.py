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
"""Hy4-Flash Engram hashing against a per-token port of upstream's kernel."""

from types import SimpleNamespace

import numpy as np
import pytest

from vllm_torchtpu.models.hy_v4_flash.engram import EngramHasher, head_range

VOCAB = 300
PAD = 7


def _config():
    return SimpleNamespace(
        engram_layer_ids=[2, 12],
        engram_max_ngram_size=3,
        engram_n_head_per_ngram=4,
        engram_pad_id=PAD,
        vocab_size=VOCAB,
        engram_seed=0,
        engram_layer_head_vocab_sizes={
            "2": [[101, 103, 107, 109], [113, 127, 131, 137]],
            "12": [[139, 149, 151, 157], [163, 167, 173, 179]],
        },
    )


def _reference(config, lookup, ids):
    """Upstream `_ngram_hash_kernel` for one request, one token at a time."""
    compressed = int(lookup.max()) + 1
    token_map = list(lookup) + [int(lookup[PAD])] * (VOCAB - len(lookup))
    pad_id = token_map[PAD]
    bound = max(1, (np.iinfo(np.int64).max // compressed) // 2)
    out = []
    for layer_id in config.engram_layer_ids:
        mult = (
            np.random.default_rng(10007 * layer_id).integers(
                0, bound, size=3, dtype=np.int64
            )
            * 2
            + 1
        )
        sizes = [
            p for o in config.engram_layer_head_vocab_sizes[str(layer_id)] for p in o
        ]
        offsets = np.cumsum([0, *sizes[:-1]])
        rows = []
        for pos, own in enumerate(ids):
            if own < 0 or own >= VOCAB or own == PAD:
                rows.append([-1] * 8)
                continue
            rolling, blocked, row = np.int64(0), False, []
            for shift in range(3):
                h = pos - shift
                tid = ids[h] if h >= 0 else -1
                blocked |= h < 0 or tid < 0 or tid >= VOCAB
                value = pad_id if blocked else token_map[tid]
                with np.errstate(over="ignore"):
                    rolling ^= np.int64(value) * mult[shift]
                if shift:
                    for head in range(4):
                        col = (shift - 1) * 4 + head
                        row.append(int(rolling % sizes[col]) + int(offsets[col]))
            rows.append(row)
        out.append(rows)
    return np.array(out)


def test_buckets_match_reference():
    rng = np.random.default_rng(1)
    config = _config()
    lookup = rng.integers(0, 120, size=VOCAB - 20)
    hasher = EngramHasher(config)
    hasher.load_lookup(lookup)
    ids = rng.integers(0, VOCAB + 10, size=40)
    ids[[3, 17]] = PAD
    history = np.full((len(ids), 3), -1, dtype=np.int64)
    for shift in range(3):
        history[shift:, shift] = ids[: len(ids) - shift]
    np.testing.assert_array_equal(
        hasher.buckets(history), _reference(config, lookup, list(ids))
    )


@pytest.mark.parametrize("tp", [1, 2, 8])
def test_head_range_covers_heads(tp):
    sizes = [5, 9, 3, 7, 11, 2, 8, 6, 4, 10, 1, 12, 5, 6, 7, 8]
    ranges = [head_range(sizes, tp, r) for r in range(tp)]
    assert ranges[0][0] == 0 and ranges[-1][1] == len(sizes)
    assert all(a[1] == b[0] and a[0] < a[1] for a, b in zip(ranges, ranges[1:]))
