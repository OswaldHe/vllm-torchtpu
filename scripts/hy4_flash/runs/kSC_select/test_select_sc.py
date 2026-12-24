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
"""The SparseCore group selection against a NumPy sort."""

import functools

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from vllm_torchtpu.kernels.hy_v4_flash import select_sc
from vllm_torchtpu.kernels.sparse_core.support import get_sparse_core_info

WIDTH = 128


def _sortable(scores):
    bits = scores.view(np.int32)
    return np.where(bits < 0, bits ^ np.int32(0x7FFFFFFF), bits).astype(np.int32)


def _reference(scores, upper, budget):
    """Each row's bits: its best `budget` visible groups (ties to the lower
    group) and its own, or every visible group within the budget."""
    out = np.zeros((len(upper), WIDTH), np.uint32)
    for r, u in enumerate(upper):
        if u > budget:
            order = np.lexsort((np.arange(u), -scores[r, :u].astype(np.float64)))
            keep = order[:budget].tolist()
        else:
            keep = list(range(u))
        for g in keep + [u]:
            out[r, g // 32] |= np.uint32(1) << np.uint32(g % 32)
    return out.view(np.int32)


def _rows(rng, rows, groups, budget):
    scores = (rng.standard_normal((rows, groups)) * 3).astype(np.float32)
    upper = rng.integers(budget + 1, groups, rows).astype(np.int32)
    upper[:4] = [groups - 1, budget, 3, 0]  # the last group; within budget
    scores[4] = 1.0  # all ties
    scores[5, 100:400] = scores[5, 7]  # ties across the k-th score
    scores[6] = -np.abs(scores[6])
    upper[7] = budget + 1  # one over
    return scores, upper


@pytest.mark.tpu_test
@pytest.mark.parametrize("num_rows", [1, 8, 32, 45, 72])
@pytest.mark.parametrize(("groups", "budget"), [(2560, 511), (512, 7)])
def test_select_words_matches_a_sort(num_rows, groups, budget):
    sc_info = get_sparse_core_info()  # not at collection: it claims the TPU
    if sc_info is None:
        pytest.skip("needs SparseCores")
    rng = np.random.default_rng(num_rows)
    rows = 72
    scores, upper = _rows(rng, rows, groups, budget)
    # Whatever lies at or past a row's visible groups is ignored.
    keys = np.where(
        np.arange(groups)[None] < upper[:, None], _sortable(scores), 12345
    ).astype(np.int32)
    meta = np.concatenate([np.full(select_sc.META_HEAD, num_rows), upper])
    fn = jax.jit(
        functools.partial(
            select_sc.select_words,
            tokens=rows + 5,
            width=WIDTH,
            budget=budget,
            sc_info=sc_info,
        )
    )
    out = np.asarray(
        fn(jnp.asarray(keys.view(np.float32)), jnp.asarray(meta, jnp.int32))
    )
    assert out.shape == (rows + 5, 1, WIDTH)
    expect = _reference(scores[:num_rows], upper[:num_rows], budget)
    for r in range(num_rows):
        np.testing.assert_array_equal(out[r, 0], expect[r], err_msg=f"row {r}")
