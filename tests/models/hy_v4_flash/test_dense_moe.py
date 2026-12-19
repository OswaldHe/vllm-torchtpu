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
"""Hy4-Flash's decode-sized MoE steps on the dense-expert kernel: which
steps take it, and the op's routed sum against a PyTorch reference."""

from types import SimpleNamespace

import pytest
import torch

HIDDEN, INTER, EXPERTS, TOPK, LIMIT = 256, 256, 8, 4, 10.0


def _method(**overrides):
    calls = []
    fields = dict(
        _use_adaptive_fused_moe=False,
        _tpu_activation_str="silu_and_mul_with_clamp",
        apply_monolithic=lambda **kwargs: calls.append(kwargs) or "inner",
    )
    return SimpleNamespace(**(fields | overrides)), calls


def _layer(**overrides):
    fields = dict(
        moe_config=SimpleNamespace(is_sequence_parallel=False),
        _experts_start=torch.zeros((), dtype=torch.int32),
        w13_weight=torch.zeros(EXPERTS, HIDDEN, 2 * INTER, dtype=torch.float8_e4m3fn),
        w2_weight=torch.zeros(EXPERTS, INTER, HIDDEN, dtype=torch.float8_e4m3fn),
        w13_weight_scale_inv=torch.ones(EXPERTS, 1, 1, 2 * INTER),
        w2_weight_scale_inv=torch.ones(EXPERTS, 1, 1, HIDDEN),
    )
    return SimpleNamespace(**(fields | overrides))


@pytest.mark.parametrize(
    "rows,method_fields,layer_fields,extra,dense",
    [
        (16, {}, {}, {}, True),
        (256, {}, {}, {}, True),
        (264, {}, {}, {}, False),
        (12, {}, {}, {}, False),
        (16, {}, {}, {"x_scale": torch.ones(16)}, False),
        (16, {"_use_adaptive_fused_moe": True}, {}, {}, False),
        (16, {"_tpu_activation_str": "silu"}, {}, {}, False),
        (16, {}, {"_experts_start": None}, {}, False),
        (16, {}, {"moe_config": SimpleNamespace(is_sequence_parallel=True)}, {}, False),
        (16, {}, {"w13_weight": torch.zeros(EXPERTS, HIDDEN, 2 * INTER)}, {}, False),
    ],
)
def test_takes_only_decode_sized_default_fp8_steps(
    monkeypatch, rows, method_fields, layer_fields, extra, dense
):
    from vllm_torchtpu.models.hy_v4_flash import model

    method, inner_calls = _method(**method_fields)
    apply = model.DenseDecodeMoE(method, LIMIT)
    op_calls = []
    monkeypatch.setattr(apply, "_op", lambda *args: op_calls.append(args) or "dense")
    monkeypatch.setattr(
        model.moe_routing,
        "route",
        lambda layer, x, logits, **kw: (
            torch.ones(x.shape[0], TOPK),
            torch.zeros(x.shape[0], TOPK, dtype=torch.int32),
        ),
    )
    monkeypatch.setattr(
        model.token_padding,
        "get_padding_mask_for_tokens",
        lambda rows: torch.arange(rows) >= 3,
    )
    out = apply(
        layer=_layer(**layer_fields),
        x=torch.zeros(rows, HIDDEN, dtype=torch.bfloat16),
        router_logits=torch.zeros(rows, 64),
        **extra,
    )
    assert out == ("dense" if dense else "inner")
    assert len(op_calls) == int(dense) and len(inner_calls) == int(not dense)
    if dense:
        live = op_calls[0][3]
        assert live.dtype == torch.int32
        assert live.tolist() == [1, 1, 1] + [0] * (rows - 3)


def test_installs_only_on_the_tpu_fp8_method():
    from vllm_torchtpu.layers.adapter.quantization.fp8 import VllmFp8MoEMethodTPU
    from vllm_torchtpu.models.hy_v4_flash.model import (
        DenseDecodeMoE,
        use_dense_decode_moe,
    )

    other = SimpleNamespace(quant_method=SimpleNamespace(apply_monolithic=print))
    assert not use_dense_decode_moe(other, LIMIT)
    assert other.quant_method.apply_monolithic is print

    method = object.__new__(VllmFp8MoEMethodTPU)
    fp8 = SimpleNamespace(quant_method=method)
    assert use_dense_decode_moe(fp8, LIMIT)
    assert isinstance(method.apply_monolithic, DenseDecodeMoE)


def _reference(x, ids, weights, live, start, w1, w2, s1, s2):
    out = torch.zeros(x.shape, dtype=torch.float32)
    local = ids - start
    routed = (local >= 0) & (local < EXPERTS) & live.bool()[:, None]
    for e in range(EXPERTS):
        c = torch.where(routed & (local == e), weights, 0).sum(1, keepdim=True)
        h = x.float() @ w1[e].float() * s1[e, 0]
        gate = h[:, :INTER].clamp(max=LIMIT)
        up = h[:, INTER:].clamp(-LIMIT, LIMIT)
        a = (torch.nn.functional.silu(gate) * up).bfloat16().float()
        y = (a @ w2[e].float() * s2[e, 0]).bfloat16().float()
        out += torch.where(c != 0, y * c, 0)
    return out


@pytest.mark.tpu_test
def test_op_matches_reference():
    from vllm_torchtpu.models.hy_v4_flash.model import _dense_moe_op

    gen = torch.Generator().manual_seed(0)
    rows, live_rows, start = 32, 20, 8
    x = torch.randn(rows, HIDDEN, generator=gen).bfloat16()
    ids = torch.stack(
        [torch.randperm(4 * EXPERTS, generator=gen)[:TOPK] for _ in range(rows)]
    ).int()
    weights = torch.rand(rows, TOPK, generator=gen)
    live = (torch.arange(rows) < live_rows).int()
    w1 = (torch.randn(EXPERTS, HIDDEN, 2 * INTER, generator=gen) * 8).to(
        torch.float8_e4m3fn
    )
    w2 = (torch.randn(EXPERTS, INTER, HIDDEN, generator=gen) * 8).to(
        torch.float8_e4m3fn
    )
    s1 = torch.rand(EXPERTS, 1, 1, 2 * INTER, generator=gen) / 256
    s2 = torch.rand(EXPERTS, 1, 1, HIDDEN, generator=gen) / 256
    start_t = torch.tensor(start, dtype=torch.int32)
    args = (x, ids, weights, live, start_t, w1, w2, s1, s2)

    got = _dense_moe_op(LIMIT)(*(t.to("tpu") for t in args)).cpu()
    want = _reference(x, ids, weights, live, start, w1, w2, s1, s2)

    assert got.dtype == torch.bfloat16
    assert (got[live_rows:] == 0).all()
    torch.testing.assert_close(got.float(), want, rtol=2e-2, atol=2e-2)
