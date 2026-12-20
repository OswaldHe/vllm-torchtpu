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
"""Hy4-Flash Engram rows read by the TensorCore's DMA engines from host memory.

Each chip keeps its hash heads' table rows in pinned host memory, about 2.5
GiB per head and layer, which does not fit in HBM next to the model. A
TensorCore DMA can read pinned host memory, but only into HBM and only in
whole 4 KiB tiles at 4 KiB-aligned addresses. So the rows are stored in
tiles:

- `pack_tiles` puts 16 rows of up to `ROW_WORDS` u32 words in each `[8, 128]`
  u32 tile, two rows per sublane (row `2s` in lanes `[0, 64)`, row `2s + 1` in
  lanes `[64, 128)`).
- The host table is `[8, tiles * 128]`: tile `j` is columns
  `[128 j, 128 j + 128)`, 4 KiB contiguous at offset `4096 j` in its
  `(8, 128)`-tiled layout. (A `[tiles, 8, 128]` array has the same bytes, but
  Mosaic addresses its leading index in 512-byte rows, which a host DMA
  refuses.)

`engram_gather` copies the tile of every requested row into HBM, then picks
the row out of its tile with XLA gathers. A row costs a 4 KiB read; at about
28 GB/s per chip that is 0.15 us a row, against a host round trip of
milliseconds per decode step.
"""

from __future__ import annotations

from collections.abc import Sequence

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.kernels.cost_estimate import estimate

HOST = jax.memory.Space.Host
TILE_ROWS = 16
ROW_WORDS = 64
TILE_BYTES = 8 * 128 * 4
_INFLIGHT = 32


def num_tiles(rows: int) -> int:
    return -(-rows // TILE_ROWS)


def pack_tiles(rows: np.ndarray, tiles: int | None = None) -> np.ndarray:
    """`[R, W]` 32-bit rows (`W <= ROW_WORDS`) as `[tiles, 8, 128]`.

    The result's tile `j` holds rows `16 j ..`; `[tiles, 8, 128]` -> `[8,
    tiles * 128]` (transpose the first two axes) is the host table's layout.
    `tiles` (at least `num_tiles(R)`) pads with zero tiles.
    """
    count, words = rows.shape
    if rows.dtype.itemsize != 4 or words > ROW_WORDS:
        raise ValueError(f"Rows must be 32-bit with at most {ROW_WORDS} words")
    tiles = num_tiles(count) if tiles is None else tiles
    if tiles < num_tiles(count):
        raise ValueError(f"{count} rows need {num_tiles(count)} tiles, not {tiles}")
    out = np.zeros((tiles * TILE_ROWS, ROW_WORDS), rows.dtype)
    out[:count, :words] = rows
    return out.reshape(-1, 8, 128)


def _gather_kernel(tiles_ref, *refs, heads: int, tokens: int):
    tables, out_ref, sem = refs[:heads], refs[heads], refs[heads + 1]

    def copy(t, h, slot):
        col = pl.multiple_of(tiles_ref[t * heads + h] * 128, 128)
        return pltpu.make_async_copy(
            tables[h].at[:, pl.ds(col, 128)], out_ref.at[t, h], sem.at[slot]
        )

    window = min(_INFLIGHT, tokens)
    for t in range(window):
        for h in range(heads):
            copy(t, h, t * heads + h).start()

    def body(t, carry):
        base = lax.rem(t, window) * heads
        for h in range(heads):
            copy(t, h, base + h).wait()

        @pl.when(t + window < tokens)
        def _():
            for h in range(heads):
                copy(t + window, h, base + h).start()

        return carry

    lax.fori_loop(0, tokens, body, 0)


def _gather_tiles(tiles: jax.Array, tables: Sequence[jax.Array]) -> jax.Array:
    """`[T, H, 8, 128]` in HBM: the tile `tiles[t, h]` of table `h`."""
    tokens, heads = tiles.shape
    assert len(tables) == heads, (len(tables), heads)
    window = min(_INFLIGHT, tokens)
    return pl.pallas_call(
        lambda *refs: _gather_kernel(*refs, heads=heads, tokens=tokens),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1,
            grid=(1,),
            in_specs=[pl.BlockSpec(memory_space=HOST)] * heads,
            out_specs=pl.BlockSpec(memory_space=pltpu.HBM),
            scratch_shapes=[pltpu.SemaphoreType.DMA((window * heads,))],
        ),
        out_shape=pltpu.HBM((tokens, heads, 8, 128), tables[0].dtype),
        cost_estimate=estimate(bytes_accessed=2 * tokens * heads * TILE_BYTES),
        name="hy4_flash_engram_gather",
    )(tiles.reshape(-1), *tables)


def engram_gather(
    rows: jax.Array,
    live: jax.Array,
    tables: Sequence[jax.Array],
    *,
    head_dim: int,
) -> jax.Array:
    """This chip's Engram table rows for a chunk of tokens.

    Args:
        rows: `[T, H]` int32 row of each token in each local head's table.
        live: `[T]`, nonzero for tokens with rows; the others come back zero.
        tables: `H` host tables, `[8, tiles * 128]` 32-bit words each
            (`pack_tiles`), in pinned host memory.
        head_dim: bf16 values per row.

    Returns:
        `[T, H * head_dim]` bf16.
    """
    tokens, heads = rows.shape
    words = head_dim // 2
    assert head_dim % 2 == 0 and words <= ROW_WORDS, head_dim
    live = live != 0
    rows = jnp.where(live[:, None], rows, 0)
    tiles = _gather_tiles(rows // TILE_ROWS, tables)  # [T, H, 8, 128]
    slot = rows % TILE_ROWS
    # The sublane of each row, then its half of the sublane.
    sublanes = tiles.reshape(tokens * heads * 8, 128)
    pick = jnp.arange(tokens * heads, dtype=jnp.int32) * 8 + slot.reshape(-1) // 2
    pair = jnp.take(sublanes, pick, axis=0)  # [T * H, 128]
    half = jnp.where(
        (slot.reshape(-1) % 2 == 0)[:, None], pair[:, :ROW_WORDS], pair[:, ROW_WORDS:]
    )[:, :words]
    values = lax.bitcast_convert_type(half, jnp.bfloat16)  # [T * H, words, 2]
    values = values.reshape(tokens, heads * head_dim)
    return jnp.where(live[:, None], values, jnp.zeros_like(values))
