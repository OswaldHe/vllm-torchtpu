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
"""One stacked tensor for each per-layer copy of a small parameter.

Every parameter and buffer is an input of the compiled forward, and the host
pays for each input at every launch. Hy4-Flash's decoder layers carry 919
small tensors (norm weights, iHC gates, RoPE frequencies, attention sinks,
routing biases, ...), more than half of the forward's 1,587 inputs.

`bank_small_tensors` runs once the model is loaded. For each tensor name
repeated across the layers of a `layers` list, it stacks the layers' copies
into one buffer of the root module, and each layer then reads its row
through a property instead of its own parameter. The compiled forward takes
the stack as one input and slices it inside the graph: on a v6e-8 the
forward has 939 inputs and its launch takes 0.89 instead of 1.09 ms.
"""

from __future__ import annotations

import collections
import re
from typing import Any

import torch
from torch import nn

from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)

# Larger tensors keep their own input: their per-step cost is the same, and a
# stack would copy them once more at load.
MAX_NUMEL = 16384
_LAYER = re.compile(r"^(?P<stack>(?:.*\.)?layers)\.(?P<index>\d+)(?P<rest>\..*)?$")
_ROWS = "_banked_rows"
_SUBCLASSES: dict[tuple[type, frozenset[str]], type] = {}


def _read(name: str):
    def get(module: nn.Module) -> torch.Tensor:
        root, bank, index = module.__dict__[_ROWS][name]
        return getattr(root, bank)[index]

    return property(get)


def _banked_class(cls: type, names: frozenset[str]) -> type:
    """A subclass of `cls` (same name) on which `names` are properties.

    One per set of names, so a property never hides a tensor an instance
    kept, and other instances of `cls` keep their own attributes.
    """
    sub = _SUBCLASSES.get((cls, names))
    if sub is None:
        attrs: dict[str, Any] = {name: _read(name) for name in names}
        attrs["__module__"] = cls.__module__
        sub = type(cls.__name__, (cls,), attrs)
        sub.__qualname__ = cls.__qualname__
        _SUBCLASSES[(cls, names)] = sub
    return sub


def bank_small_tensors(root: nn.Module, max_numel: int = MAX_NUMEL) -> int:
    """Stack each per-layer small parameter or buffer of `root` into one
    buffer; returns how many tensors now read from a stack.

    The copies of a tensor that two or more layers of a list hold with one
    dtype, shape and device are stacked; a layer whose copy differs keeps its
    own. The rows keep their values, so the forward computes what it computed
    before. Run it after the last weight load: the stacked tensors are no
    longer parameters that a loader finds by name.
    """
    groups: dict[tuple, list[tuple[int, nn.Module, str, torch.Tensor]]] = (
        collections.defaultdict(list)
    )
    for qualname, module in root.named_modules():
        match = _LAYER.match(qualname)
        if match is None:
            continue
        for kind, tensors in (("p", module._parameters), ("b", module._buffers)):
            for name, tensor in tensors.items():
                if tensor is None or tensor.numel() > max_numel:
                    continue
                key = (
                    match["stack"],
                    match["rest"] or "",
                    name,
                    kind,
                    tensor.dtype,
                    tuple(tensor.shape),
                    tensor.device,
                )
                groups[key].append((int(match["index"]), module, name, tensor))

    rows: dict[nn.Module, dict[str, tuple[nn.Module, str, int]]] = {}
    for number, members in enumerate(groups.values()):
        if len(members) < 2:
            continue
        members.sort(key=lambda m: m[0])
        bank = f"_bank_{number}"
        stacked = torch.stack([tensor.detach() for _, _, _, tensor in members])
        root.register_buffer(bank, stacked, persistent=False)
        for row, (_, module, name, _) in enumerate(members):
            rows.setdefault(module, {})[name] = (root, bank, row)
    for module, names in rows.items():
        if _ROWS in module.__dict__:
            raise RuntimeError(f"{type(module).__name__} is already banked")
        for name in names:
            module._parameters.pop(name, None)
            module._buffers.pop(name, None)
        module.__class__ = _banked_class(type(module), frozenset(names))
        module.__dict__[_ROWS] = names
    banked = sum(len(names) for names in rows.values())
    logger.info_once("Stacked %d per-layer small tensors into banks", banked)
    return banked
