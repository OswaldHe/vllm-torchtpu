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

import os
import subprocess
import sys

import pytest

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
