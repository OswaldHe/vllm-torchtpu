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
"""The Pallas all-reduce on 8 interpreted CPU devices.

The check runs in a subprocess: the CPU device count is fixed when JAX
starts, and the rest of the session expects one CPU device.
"""

import functools
import os
import subprocess
import sys

import jax
import jax.numpy as jnp
import pytest
from jax.sharding import AbstractDevice, AbstractMesh, NamedSharding
from jax.sharding import PartitionSpec as P

from tests.utils.cost_estimates import kernel_cost_estimates
from vllm_torchtpu.kernels.collectives import all_reduce

_CHECK = """
import functools
import jax
import jax.numpy as jnp
import numpy as np
from jax.sharding import Mesh, PartitionSpec as P

from vllm_torchtpu.kernels.collectives import all_reduce

n = 8
mesh = Mesh(np.array(jax.devices()[:n]), ("x",))
# Two-shot splits: 8 column slices, a 2 x 4 grid ([64, 1536] and
# [128, 512]) and a 4 x 2 grid ([128, 256]).
cases = (
    (True, 16, 2048),
    (False, 16, 2048),
    (False, 64, 1536),
    (False, 128, 512),
    (False, 128, 256),
)
assert [all_reduce.two_shot_split(r, c, n) for _, r, c in cases[1:]] == [
    (1, 8),
    (2, 4),
    (2, 4),
    (4, 2),
]
for oneshot, rows, cols in cases:
    x = jax.random.normal(jax.random.key(cols), (n * rows, cols), jnp.float32)
    x = x.astype(jnp.bfloat16)
    total = x.astype(jnp.float32).reshape(n, rows, cols).sum(0)
    want = np.asarray(total.astype(jnp.bfloat16).astype(jnp.float32))
    kernel = functools.partial(
        all_reduce.all_reduce_shard,
        axis_name="x",
        num_devices=n,
        oneshot=oneshot,
        collective_id=0,
        interpret=True,
    )
    run = jax.jit(
        jax.shard_map(
            kernel,
            mesh=mesh,
            in_specs=P("x"),
            out_specs=P("x"),
            check_vma=False,
        )
    )
    got = np.asarray(run(x).astype(jnp.float32)).reshape(n, rows, cols)
    for device in range(n):
        np.testing.assert_array_equal(got[device], want)

# The ring in the link order of a 2 x 4 grid of devices (not mesh order).
# Its layouts: [32, 2048] in 16 column blocks of 2 row pieces, [32, 8192] in
# 16 column blocks of 4 column pieces, [64, 1536] in 4 x 4 blocks and
# [256, 384] in 16 row blocks, unsplit.
# With a 400 KiB VMEM budget, [64, 2048] is reduced in 2 row chunks and
# [64, 4096] in 4, one ring pass each.
ring = (0, 2, 4, 6, 7, 5, 3, 1)
budget = all_reduce.RING_VMEM_BUDGET
small = 400 * 1024
ring_cases = (
    (32, 2048, budget),
    (32, 8192, budget),
    (64, 1536, budget),
    (256, 384, budget),
    (64, 2048, small),
    (64, 4096, small),
)
assert [all_reduce.ring_layout(r, c, n) for r, c, _ in ring_cases[:4]] == [
    (1, 16, 16, 128, 2),
    (1, 16, 32, 128, 4),
    (4, 4, 16, 384, 1),
    (16, 1, 16, 384, 1),
]
chunks = [all_reduce.ring_chunks(r, c, n, 2, b) for r, c, b in ring_cases]
assert chunks == [1, 1, 1, 1, 2, 4], chunks
for rows, cols, vmem_budget in ring_cases:
    x = jax.random.normal(jax.random.key(rows), (n * rows, cols), jnp.float32)
    x = x.astype(jnp.bfloat16)
    want = np.asarray(x.astype(jnp.float32).reshape(n, rows, cols).sum(0))
    kernel = functools.partial(
        all_reduce.all_reduce_ring_shard,
        axis_name="x",
        num_devices=n,
        ring=ring,
        collective_id=0,
        vmem_budget=vmem_budget,
        interpret=True,
    )
    run = jax.jit(
        jax.shard_map(
            kernel, mesh=mesh, in_specs=P("x"), out_specs=P("x"), check_vma=False
        )
    )
    got = np.asarray(run(x).astype(jnp.float32)).reshape(n, rows, cols)
    for device in range(n):
        np.testing.assert_array_equal(got[device], got[0])
    # Rounded to bf16 at each of the 7 hops, as XLA's ring all-reduce is.
    np.testing.assert_allclose(got[0], want, rtol=0, atol=0.02 * np.abs(want).max())
"""


@pytest.mark.timeout(900)
def test_all_reduce_matches_sum():
    env = {
        **os.environ,
        "JAX_PLATFORMS": "cpu",
        "XLA_FLAGS": "--xla_force_host_platform_device_count=8",
    }
    result = subprocess.run(
        [sys.executable, "-c", _CHECK],
        env=env,
        capture_output=True,
        text=True,
        timeout=900,
    )
    assert result.returncode == 0, result.stderr[-4000:]


@pytest.mark.parametrize(
    ("kernel", "name", "sends", "summed", "reads"),
    [
        # The whole tensor to each of the 7 others, all of it summed.
        (dict(oneshot=True), "all_reduce_oneshot", 7, 1, 8),
        # 7/8 of it out to scatter and again to gather, 1/8 of it summed.
        (dict(oneshot=False), "all_reduce_twoshot", 7 / 4, 1 / 8, 1),
        (dict(ring=(0, 2, 4, 6, 7, 5, 3, 1)), "all_reduce_ring", 7 / 4, 1 / 8, 1),
    ],
)
def test_all_reduce_estimates_its_sends(kernel, name, sends, summed, reads):
    """Lowered for 8 TPU chips on any backend: an abstract mesh."""
    n, rows, cols = 8, 16, 2048
    fn = all_reduce.all_reduce_shard if "oneshot" in kernel else None
    fn = functools.partial(
        fn or all_reduce.all_reduce_ring_shard,
        axis_name="x",
        num_devices=n,
        collective_id=0,
        **kernel,
    )
    tpu = AbstractDevice("TPU v6 lite", n, "tpu")
    mesh = AbstractMesh((n,), ("x",), abstract_device=tpu)
    x = jax.ShapeDtypeStruct(
        (n * rows, cols), jnp.bfloat16, sharding=NamedSharding(mesh, P("x"))
    )
    run = jax.shard_map(
        fn, mesh=mesh, in_specs=P("x"), out_specs=P("x"), check_vma=False
    )
    got = kernel_cost_estimates(run, x, mesh=mesh)[name]
    size = rows * cols  # one device's tensor
    assert got["flops"] == round((n - 1) * summed * size)
    assert got["remote_bytes_transferred"] == round(sends * 2 * size)
    assert got["bytes_accessed"] == (reads + 1) * 2 * size
