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
"""TPU test of the fused gated MLA output against the unfused math.

The reference is the PyTorch path's sequence of XLA ops on the same weight
layouts. Only the matmuls' accumulation order differs, so the output may
differ from it by the bf16 rounding of an intermediate.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tests.utils.cost_estimates import kernel_cost_estimates
from vllm_torchtpu.kernels.mla import gated_output

pytestmark = pytest.mark.tpu_test

HIDDEN, LATENT, V_DIM = 3072, 512, 256


@jax.jit
def _reference(attn, x, w_uv, w_gate, w_o):
    v = jnp.einsum("thl,hlv->thv", attn, w_uv, preferred_element_type=jnp.float32)
    v = v.astype(jnp.bfloat16).reshape(attn.shape[0], -1)
    gate = jnp.dot(x, w_gate.T, preferred_element_type=jnp.float32).astype(jnp.bfloat16)
    y = v.astype(jnp.float32) * jax.nn.sigmoid(gate.astype(jnp.float32))
    out = jnp.dot(y.astype(jnp.bfloat16), w_o.T, preferred_element_type=jnp.float32)
    return out.astype(jnp.bfloat16)


@pytest.mark.parametrize(
    "num_tokens, heads",
    [
        (8, 8),  # the fewest tokens
        (16, 8),  # decode, sliding-window layer heads
        (16, 4),  # decode, DSA layer heads
        (600, 4),  # a partial last token block
        (512, 8),  # two whole token blocks
    ],
)
def test_mla_gated_output_matches_unfused_math(num_tokens, heads):
    rng = np.random.default_rng(num_tokens + heads)

    def array(*shape, scale=1.0):
        return jnp.asarray(rng.standard_normal(shape) * scale, jnp.bfloat16)

    args = (
        array(num_tokens, heads, LATENT),
        array(num_tokens, HIDDEN),
        array(heads, LATENT, V_DIM, scale=LATENT**-0.5),
        array(heads * V_DIM, HIDDEN, scale=HIDDEN**-0.5),
        array(HIDDEN, heads * V_DIM, scale=(heads * V_DIM) ** -0.5),
    )
    got = np.asarray(gated_output.mla_gated_output(*args), np.float32)
    want = np.asarray(_reference(*args), np.float32)
    assert got.shape == want.shape
    # Two to four bf16 ulps of the largest value: an intermediate rounded the
    # other way, carried through o_proj.
    tol = 2.0**-6 * np.abs(want).max()
    np.testing.assert_allclose(got, want, rtol=0, atol=tol)
    assert np.mean(got == want) > 0.3, "too few bit-exact values"


def test_mla_gated_output_rejects_ragged_token_counts():
    args = (
        jnp.zeros((12, 4, LATENT), jnp.bfloat16),
        jnp.zeros((12, HIDDEN), jnp.bfloat16),
        jnp.zeros((4, LATENT, V_DIM), jnp.bfloat16),
        jnp.zeros((4 * V_DIM, HIDDEN), jnp.bfloat16),
        jnp.zeros((HIDDEN, 4 * V_DIM), jnp.bfloat16),
    )
    with pytest.raises(NotImplementedError, match="multiple of 8 tokens"):
        gated_output.mla_gated_output(*args)


def test_mla_gated_output_estimates_w_uv_twice_per_head_pair():
    heads, tokens = 8, 16
    width = heads * V_DIM
    args = (
        jnp.zeros((tokens, heads, LATENT), jnp.bfloat16),
        jnp.zeros((tokens, HIDDEN), jnp.bfloat16),
        jnp.zeros((heads, LATENT, V_DIM), jnp.bfloat16),
        jnp.zeros((width, HIDDEN), jnp.bfloat16),
        jnp.zeros((HIDDEN, width), jnp.bfloat16),
    )
    got = kernel_cost_estimates(gated_output.mla_gated_output, *args)
    values = tokens * width
    assert got["mla_gated_output"] == {
        "flops": 2 * 2 * values * LATENT + 2 * 2 * values * HIDDEN + values,
        "transcendentals": values,
        "bytes_accessed": 2
        * (tokens * heads * LATENT + 2 * tokens * HIDDEN + heads * LATENT * V_DIM)
        + 2 * 2 * width * HIDDEN,
        "remote_bytes_transferred": 0,
    }
