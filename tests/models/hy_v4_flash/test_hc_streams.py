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
"""The iHC streams enter the first layer as the one embedding stream: the
traced shapes of its two iHC mixes, the second writing out the streams."""

from types import SimpleNamespace

import torch
from torch._subclasses.fake_tensor import FakeTensorMode

HC, DIM, TOKENS = 4, 384, 32


def test_first_layer_mixes_take_the_one_embedding_stream():
    from vllm_torchtpu.models.hy_v4_flash.model import HCLayer

    config = SimpleNamespace(
        hc_mult=HC, hidden_size=DIM, rms_norm_eps=1e-6, hc_eps=1e-6, hc_magnitude=2.0
    )
    with FakeTensorMode(allow_non_fake_inputs=True):
        attn_mix, mlp_mix = HCLayer(config), HCLayer(config)
        # The mixes read only the norms' weights.
        norm = SimpleNamespace(weight=torch.empty(DIM, dtype=torch.bfloat16))
        embeds = torch.empty(TOKENS, DIM, dtype=torch.bfloat16)
        hidden, x, post = attn_mix.mix(embeds, norm, None)
        assert hidden is embeds
        assert x.shape == (TOKENS, DIM) and post.shape == (TOKENS, HC)
        out = torch.empty(TOKENS, DIM, dtype=torch.bfloat16)
        hidden, x, post = mlp_mix.mix(hidden, norm, (out, post, norm))
        assert hidden.shape == (TOKENS, HC * DIM)
        assert x.shape == (TOKENS, DIM) and post.shape == (TOKENS, HC)
