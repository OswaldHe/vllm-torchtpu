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
"""Hy4-Flash's expert routing on the sigmoid routing kernel: which layers
take it, and its experts and weights against the TPU `select_experts`."""

from types import SimpleNamespace

import pytest
import torch

EXPERTS, TOPK = 512, 16


def _experts(**overrides):
    fields = dict(
        custom_routing_function=None,
        scoring_func="sigmoid",
        e_score_correction_bias=torch.zeros(EXPERTS),
        use_grouped_topk=True,
        num_expert_group=1,
        topk_group=1,
        hash_indices_table=None,
        top_k=TOPK,
        renormalize=True,
        routed_scaling_factor=2.5,
    )
    return SimpleNamespace(**(fields | overrides))


def test_routing_kernel_takes_only_ungrouped_sigmoid_bias_routing():
    from vllm_torchtpu.models.hy_v4_flash.model import use_routing_kernel

    plain = _experts()
    assert use_routing_kernel(plain)
    assert plain.custom_routing_function is not None
    for experts in (
        _experts(scoring_func="softmax"),
        _experts(e_score_correction_bias=None),
        _experts(num_expert_group=8, topk_group=4),
        _experts(hash_indices_table=torch.zeros(4, TOPK)),
        _experts(custom_routing_function=print),
    ):
        routing = experts.custom_routing_function
        assert not use_routing_kernel(experts)
        assert experts.custom_routing_function is routing


@pytest.mark.tpu_test
def test_routing_kernel_matches_select_experts():
    from vllm_torchtpu.layers.adapter.moe_routing import select_experts
    from vllm_torchtpu.models.hy_v4_flash.model import use_routing_kernel

    gen = torch.Generator().manual_seed(0)
    logits = torch.randn(40, EXPERTS, generator=gen)
    bias = torch.randn(EXPERTS, generator=gen) * 0.1
    hidden = torch.zeros(40, 8, dtype=torch.bfloat16)
    experts = _experts(e_score_correction_bias=bias.to("tpu"))

    want_weights, want_ids = select_experts(
        hidden.to("tpu"),
        logits.to("tpu"),
        topk=TOPK,
        renormalize=True,
        scoring_fn="sigmoid",
        layer=experts,
        topk_weights_float32=True,
    )
    assert use_routing_kernel(experts)
    weights, ids = experts.custom_routing_function(
        hidden_states=hidden.to("tpu"),
        gating_output=logits.to("tpu"),
        topk=TOPK,
        renormalize=True,
    )

    torch.testing.assert_close(ids.cpu(), want_ids.cpu(), rtol=0, atol=0)
    torch.testing.assert_close(weights.cpu(), want_weights.cpu(), rtol=1e-6, atol=0)
