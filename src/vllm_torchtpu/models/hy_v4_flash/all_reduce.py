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
"""Hy4-Flash's TP all-reduce (`distributed/tpu_communicator.ModelAllReduce`).

Small bf16 all-reduces (decode) run the two-shot Pallas kernel
(`kernels/collectives/all_reduce.py`): on a v6e-8 it takes 10.1 instead of
13.1 us for `[16, 3072]` and 11.4 instead of 14.0 us for `[32, 3072]`, and
ties at 64 rows. Larger ones keep vLLM's all-reduce.
"""

from __future__ import annotations

import functools
from collections.abc import Sequence
from typing import Any

import jax
import torch
from jax.sharding import NamedSharding
from jax.sharding import PartitionSpec as P
from torch.tpu import pallas

from vllm_torchtpu.compilation import shape_variants
from vllm_torchtpu.kernels.collectives import all_reduce as all_reduce_kernel
from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)

# Above this many rows the kernel is no faster than XLA's all-reduce.
MAX_ROWS = 32
# The kernel's barrier semaphore id; no other kernel in the Hy4-Flash
# program uses a barrier.
_COLLECTIVE_ID = 0
# bf16 rows of one (16, 128) tile.
_ROW_TILE = 16
_LANES = 128


class PallasAllReduce:
    """The two-shot Pallas all-reduce for the whole-world TP group."""

    def __init__(self, max_rows: int = MAX_ROWS) -> None:
        self.max_rows = max_rows
        self.size = 0
        self._op: Any = None

    def setup(
        self, model: torch.nn.Module, vllm_config: Any, device: torch.device
    ) -> Sequence[int] | None:
        import torch.distributed as dist
        from vllm.distributed.parallel_state import get_tp_group

        from vllm_torchtpu.distributed.ep_mesh import build_ep_mesh

        group = get_tp_group()
        if group.world_size <= 1 or group.world_size != dist.get_world_size():
            return None
        mesh = build_ep_mesh()
        if mesh is None:
            mesh = pallas.get_pallas_mesh(axis_names=("tp",))
        if mesh.size != group.world_size:
            return None
        self.size = group.world_size
        self._op = _build_op(mesh)
        logger.info_once(
            "Hy4-Flash: TP all-reduces of up to %d bf16 rows run the Pallas "
            "two-shot kernel",
            self.max_rows,
        )
        return tuple(group.ranks)

    def all_reduce(self, ranks: Sequence[int], x: torch.Tensor) -> torch.Tensor | None:
        if x.dtype != torch.bfloat16 or x.dim() != 2 or self._op is None:
            return None
        rows, cols = x.shape
        # A branch on the token count: each side gets its own trace
        # (`compilation/shape_variants.py`).
        # The MoE's latent `[T, 1536]` reduce keeps XLA's: the kernel is not
        # faster there.
        if not (
            cols % (self.size * _LANES) == 0
            and shape_variants.can_branch_on_token_count()
            and rows <= self.max_rows
            and rows % _ROW_TILE == 0
        ):
            return None
        return self._op(x)


def _build_op(mesh) -> Any:
    (axis,) = mesh.axis_names
    spec = P(axis)
    kernel = functools.partial(
        all_reduce_kernel.all_reduce_shard,
        axis_name=axis,
        num_devices=mesh.size,
        oneshot=False,
        collective_id=_COLLECTIVE_ID,
    )

    def run(x: jax.Array) -> jax.Array:
        x = jax.device_put(x, NamedSharding(mesh, spec))
        return jax.shard_map(
            kernel, mesh=mesh, in_specs=spec, out_specs=spec, check_vma=False
        )(x)

    op = pallas.jax_op(
        f"pallas::hy_v4_flash_all_reduce_{mesh.size}",
        run,
        mesh=mesh,
        input_partition_specs=(spec,),
        output_partition_specs=spec,
    )
    op.register_fake(lambda x: torch.empty_like(x))
    return op
