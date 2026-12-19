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
"""TPU test of the dense bf16 matmuls against an f32 product of the same bf16
values: only the accumulation order differs."""

import jax.numpy as jnp
import numpy as np
import pytest

from vllm_torchtpu.kernels import dense_matmul

pytestmark = pytest.mark.tpu_test


@pytest.mark.parametrize(
    "num_tokens, n, k, out_dtype",
    [
        (16, 512, 3072, jnp.float32),  # decode, Hy4-Flash's router logits
        (16, 1536, 3072, jnp.bfloat16),  # decode, its latent down projection
        (600, 3072, 1536, jnp.bfloat16),  # a partial last token block (up)
        (512, 512, 3072, jnp.float32),  # two whole token blocks
    ],
)
def test_dense_matmul_matches_an_f32_product(num_tokens, n, k, out_dtype):
    rng = np.random.default_rng(num_tokens + n)
    x = rng.standard_normal((num_tokens, k)).astype(jnp.bfloat16)
    w = (rng.standard_normal((n, k)) * k**-0.5).astype(jnp.bfloat16)

    got = dense_matmul.dense_matmul(jnp.asarray(x), jnp.asarray(w), out_dtype=out_dtype)

    assert got.shape == (num_tokens, n) and got.dtype == out_dtype
    want = x.astype(np.float32) @ w.astype(np.float32).T
    got = np.asarray(got, np.float32)
    if out_dtype == jnp.bfloat16:
        # The f32 sum, rounded once (or, near a tie, the other way).
        np.testing.assert_allclose(got, want, rtol=2.0**-8, atol=1e-6)
    else:
        np.testing.assert_allclose(got, want, rtol=1e-5, atol=1e-5)


def test_dense_matmul_rejects_a_weight_too_large_for_vmem():
    x = jnp.zeros((16, 8192), jnp.bfloat16)
    w = jnp.zeros((8192, 8192), jnp.bfloat16)  # 128 MiB
    with pytest.raises(NotImplementedError, match="keeps its weight in VMEM"):
        dense_matmul.dense_matmul(x, w)


@pytest.mark.parametrize(
    "num_tokens, n, k, out_dtype",
    [
        (16, 15104, 3072, jnp.bfloat16),  # Hy4-Flash's lm_head shard, decode
        (600, 1152, 512, jnp.float32),  # partial token and weight blocks
    ],
)
def test_streamed_dense_matmul_matches_an_f32_product(num_tokens, n, k, out_dtype):
    rng = np.random.default_rng(num_tokens + n)
    x = rng.standard_normal((num_tokens, k)).astype(jnp.bfloat16)
    w = (rng.standard_normal((n, k)) * k**-0.5).astype(jnp.bfloat16)

    got = dense_matmul.streamed_dense_matmul(
        jnp.asarray(x), jnp.asarray(w), out_dtype=out_dtype
    )

    assert got.shape == (num_tokens, n) and got.dtype == out_dtype
    want = x.astype(np.float32) @ w.astype(np.float32).T
    got = np.asarray(got, np.float32)
    rtol = 2.0**-8 if out_dtype == jnp.bfloat16 else 1e-5
    np.testing.assert_allclose(got, want, rtol=rtol, atol=1e-5)
