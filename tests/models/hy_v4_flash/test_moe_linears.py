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
"""The MoE layers' router gate and latent projections on the dense matmul
kernel: which linears take it, and its output against `F.linear`."""

import pytest
import torch


def _linear(in_size, out_size, *, bias=False, dtype=torch.bfloat16):
    from vllm.model_executor.layers.linear import ReplicatedLinear

    return ReplicatedLinear(in_size, out_size, bias=bias, params_dtype=dtype)


def test_dense_matmul_takes_only_plain_bias_free_bf16_linears(tensor_parallel_group):
    from vllm.model_executor.layers.linear import UnquantizedLinearMethod

    from vllm_torchtpu.models.hy_v4_flash.model import (
        DenseMatmulLinearMethod,
        use_dense_matmul,
    )

    plain = _linear(256, 128)
    assert use_dense_matmul(plain, torch.float32)
    assert isinstance(plain.quant_method, DenseMatmulLinearMethod)

    with_bias = _linear(256, 128, bias=True)
    fp32 = _linear(256, 128, dtype=torch.float32)
    # Another method (FP8, or the TPU's flipped layout) keeps its own layout.
    other = _linear(256, 128)
    other.quant_method = type("OtherMethod", (UnquantizedLinearMethod,), {})()
    for linear in (with_bias, fp32, other, None):
        method = getattr(linear, "quant_method", None)
        assert not use_dense_matmul(linear, torch.bfloat16)
        assert getattr(linear, "quant_method", None) is method


@pytest.mark.tpu_test
@pytest.mark.parametrize("out_dtype", [torch.float32, torch.bfloat16])
def test_dense_matmul_linear_matches_f_linear(tensor_parallel_group, out_dtype):
    from vllm_torchtpu.models.hy_v4_flash.model import use_dense_matmul

    gen = torch.Generator().manual_seed(0)
    linear = _linear(3072, 512)
    linear.weight.data = (torch.randn(512, 3072, generator=gen) / 64).bfloat16()
    x = torch.randn(48, 3072, generator=gen).bfloat16()
    want = torch.nn.functional.linear(x.float(), linear.weight.data.float())

    assert use_dense_matmul(linear, out_dtype)
    got, _ = linear.to("tpu")(x.to("tpu"))

    assert got.dtype == out_dtype
    got = got.cpu().float()
    if out_dtype == torch.float32:
        torch.testing.assert_close(got, want, rtol=1e-5, atol=1e-5)
    else:
        torch.testing.assert_close(got, want, rtol=2.0**-8, atol=1e-6)
