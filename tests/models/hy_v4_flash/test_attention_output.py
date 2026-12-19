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
"""Tests of the attention layer's output path after the MLA kernel."""

from types import SimpleNamespace

import torch

TOKENS, HEADS, LATENT, V_DIM = 12, 4, 512, 256


def test_up_project_applies_w_uv_per_head():
    from vllm_torchtpu.models.hy_v4_flash.attention import HyFlashMLA

    gen = torch.Generator().manual_seed(0)
    out = torch.randn(TOKENS, HEADS, LATENT, generator=gen).bfloat16()
    w_uv = (torch.randn(HEADS, LATENT, V_DIM, generator=gen) / 16).bfloat16()

    got = HyFlashMLA.up_project(SimpleNamespace(W_UV=w_uv), out)

    want = torch.einsum("thl,hlv->thv", out.float(), w_uv.float()).bfloat16()
    assert got.shape == (TOKENS, HEADS * V_DIM)
    # One bf16 ulp: the bmm and the einsum may sum in different orders.
    torch.testing.assert_close(got, want.flatten(1), rtol=2**-7, atol=2**-7)
