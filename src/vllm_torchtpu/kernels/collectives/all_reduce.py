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
"""All-reduce of a small `[T, D]` tensor over one mesh axis in one Pallas
kernel.

Decode all-reduces are latency bound. Inside `shard_map` over a one-axis mesh
of `n` devices, the kernel first waits until every device has entered it (so
their buffers exist), then either

- one-shot: copies its whole tensor into every other device's receive
  buffer and sums the `n` tensors; or
- two-shot: splits the tensor into `n` tile-aligned blocks (column slices
  where the width allows, else a grid of row and column blocks), sends block
  `p` to device `p` (reduce-scatter), sums the block it owns and copies the
  sum into every device's output (all-gather), sending `(n - 1) / n` of the
  tensor twice.

Every device sums the `n` contributions in f32 in device order, so all get
the same result.
"""

from __future__ import annotations

import functools

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

_LANES = 128
# bf16 rows of one (16, 128) tile: a two-shot block starts on one.
_ROW_TILE = 16
_HBM = pl.BlockSpec(memory_space=pltpu.HBM)
_MESH = pl.DeviceIdType.MESH


def _vmem_limit(interpret: bool) -> int | None:
    """Half the chip's VMEM, for the receive buffers; None (the compiler's
    default) under the interpreter, which has no chip to ask."""
    if interpret:
        return None
    return pltpu.get_tpu_info().vmem_capacity_bytes // 2


def _wait(ref, sem) -> None:
    """Wait until `sem` has counted one copy of `ref`'s bytes."""
    pltpu.make_async_copy(ref, ref, sem).wait()


def two_shot_split(rows: int, cols: int, n: int) -> tuple[int, int] | None:
    """The (row blocks, column blocks) grid of `n` tile-aligned two-shot
    blocks of a `[rows, cols]` tensor, with as many column blocks as fit;
    None if no grid does."""
    col_splits = n
    while col_splits >= 1:
        row_splits = n // col_splits
        if cols % (col_splits * _LANES) == 0 and rows % (row_splits * _ROW_TILE) == 0:
            return row_splits, col_splits
        col_splits //= 2
    return None


def _kernel(
    x_hbm,
    o_hbm,
    buf,
    acc_out,
    local_sem,
    send_sem,
    recv_sem,
    *,
    axis_name,
    n,
    oneshot,
    split,
):
    # The device index from Mosaic: an XLA `partition-id` outside the kernel
    # is not partitionable, and an index operand would be a per-rank input.
    me = lax.axis_index(axis_name)
    rows, cols = x_hbm.shape
    row_splits, col_splits = split
    height, width = rows // row_splits, cols // col_splits

    def part(ref, p):
        """Device `p`'s block of `ref` (all of it in one-shot)."""
        if oneshot:
            return ref
        first_row = pl.multiple_of((p // col_splits) * height, _ROW_TILE)
        first_col = pl.multiple_of(lax.rem(p, col_splits) * width, _LANES)
        return ref.at[pl.ds(first_row, height), pl.ds(first_col, width)]

    def send(src, dst, phase, peer):
        pltpu.make_async_remote_copy(
            src_ref=src,
            dst_ref=dst,
            send_sem=send_sem.at[phase],
            recv_sem=recv_sem.at[phase],
            device_id=(peer,),
            device_id_type=_MESH,
        ).start()

    # Own contribution, while the barrier waits.
    own = pltpu.make_async_copy(part(x_hbm, me), buf.at[me], local_sem)
    own.start()
    barrier = pltpu.get_barrier_semaphore()
    for k in range(1, n):
        pl.semaphore_signal(
            barrier, 1, device_id=(lax.rem(me + k, n),), device_id_type=_MESH
        )
    pl.semaphore_wait(barrier, n - 1)

    # Device p's contribution (its slice `me` in two-shot) lands in buf[p].
    for k in range(1, n):
        peer = lax.rem(me + k, n)
        send(part(x_hbm, peer), buf.at[me], 0, peer)
    own.wait()
    for _ in range(n - 1):
        _wait(buf.at[0], recv_sem.at[0])

    total = buf[0].astype(jnp.float32)
    for p in range(1, n):
        total += buf[p].astype(jnp.float32)
    acc_out[...] = total.astype(acc_out.dtype)

    out = pltpu.make_async_copy(acc_out, part(o_hbm, me), local_sem)
    out.start()
    if not oneshot:
        for k in range(1, n):
            send(acc_out, part(o_hbm, me), 1, lax.rem(me + k, n))
        for _ in range(n - 1):
            _wait(acc_out, recv_sem.at[1])
            _wait(acc_out, send_sem.at[1])
    for _ in range(n - 1):
        _wait(buf.at[0], send_sem.at[0])
    out.wait()


def all_reduce_shard(
    x: jax.Array,
    axis_name: str,
    num_devices: int,
    *,
    oneshot: bool,
    collective_id: int,
    interpret: bool = False,
) -> jax.Array:
    """Inside `shard_map`: `x` `[T, D]` summed over the `num_devices` of the
    mesh axis `axis_name`.

    Two-shot needs a `two_shot_split` of `x`. `collective_id` picks the
    barrier semaphore: kernels that can run in one program need distinct ids.
    """
    rows, cols = x.shape
    n = num_devices
    split = (1, 1) if oneshot else two_shot_split(rows, cols, n)
    if split is None:
        raise ValueError(f"two-shot all-reduce cannot split {x.shape} {n} ways")
    height, width = rows // split[0], cols // split[1]
    return pl.pallas_call(
        functools.partial(
            _kernel, axis_name=axis_name, n=n, oneshot=oneshot, split=split
        ),
        out_shape=jax.ShapeDtypeStruct(x.shape, x.dtype),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=0,
            grid=(1,),
            in_specs=[_HBM],
            out_specs=_HBM,
            scratch_shapes=[
                pltpu.VMEM((n, height, width), x.dtype),
                pltpu.VMEM((height, width), x.dtype),
                pltpu.SemaphoreType.DMA(()),
                pltpu.SemaphoreType.DMA((2,)),
                pltpu.SemaphoreType.DMA((2,)),
            ],
        ),
        compiler_params=pltpu.CompilerParams(
            collective_id=collective_id,
            vmem_limit_bytes=_vmem_limit(interpret),
        ),
        interpret=pltpu.InterpretParams() if interpret else False,
        name=f"all_reduce_{'one' if oneshot else 'two'}shot",
    )(x)
