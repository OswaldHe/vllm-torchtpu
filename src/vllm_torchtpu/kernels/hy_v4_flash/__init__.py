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
"""TensorCore Pallas kernels for Hy4-Flash."""

from jax.experimental.pallas import tpu as pltpu


def scoped_vmem_limit(fraction: float = 0.5, interpret: bool = False) -> int | None:
    """The VMEM a kernel may take: `fraction` of the chip's VMEM, which its
    double-buffered blocks need beyond the compiler's default scoped limit.
    None (that default) under the interpreter, which has no chip to ask."""
    if interpret:
        return None
    return int(pltpu.get_tpu_info().vmem_capacity_bytes * fraction)
