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
"""Hy4-Flash Engram: frozen hashed n-gram embeddings, host-offloaded.

Upstream vLLM's `hy_v4_flash/common/engram*.py` semantics:

- For each token, the n-grams ending at it (orders 2 and 3) are hashed with a
  rolling XOR of `token_map[id] * multiplier[shift]` (int64, wrapping); a
  missing history position (before the sequence start) blocks the rest of the
  n-gram, which then hashes the pad id. Each of 8 heads per order takes the
  hash modulo its own prime, offset into one flat table per layer
  (`[sum(primes), 96]`, about 31.7 GB in bf16 for each of the 4 layers).
- Tokens equal to `engram_pad_id` get no buckets and pass through.
- The rows are RMS-normalized per head, projected to `hc_mult` keys plus one
  value (`[hc+1, hidden]`), and gate a per-stream update of the iHC residual:
  two Pallas kernels (`kernels/hy_v4_flash/engram.py`) around the TP
  all-reduce of the projection.

The tables do not fit in HBM, so each TP rank keeps its heads' rows (the
upstream `head_range` split) in host memory. Before each forward the runner
hook (`hooks.py`) hashes the step's tokens on the host, gathers the rows and
copies them to a device buffer that the compiled forward reads.
"""

from __future__ import annotations

import ctypes
import functools
import mmap
import platform
from collections.abc import Sequence

import jax
import numpy as np
import torch
from torch import nn
from torch.tpu import pallas
from vllm.distributed import (
    get_tensor_model_parallel_rank,
    get_tensor_model_parallel_world_size,
    tensor_model_parallel_all_reduce,
)

from vllm_torchtpu.kernels.hy_v4_flash import engram as engram_kernel
from vllm_torchtpu.logger import init_logger
from vllm_torchtpu.models.hy_v4_flash.config import HYV4FlashTextConfig
from vllm_torchtpu.models.hy_v4_flash.param_bank import stacked_entries
from vllm_torchtpu.worker import cpu_pinning

logger = init_logger(__name__)

_FP32_EPS = float(torch.finfo(torch.float32).eps)
_MPOL_PREFERRED = 1
_SYS_MBIND = {"x86_64": 237, "aarch64": 235}


def head_range(sizes: Sequence[int], tp: int, rank: int) -> tuple[int, int]:
    """Upstream's balanced split of hash heads over TP ranks."""
    if not 1 <= tp <= len(sizes) or not 0 <= rank < tp:
        raise ValueError("Engram requires at least one complete hash head per TP rank")
    prefix = np.cumsum([0, *sizes]).tolist()
    boundaries = [0]
    for r in range(1, tp):
        target = prefix[-1] * r / tp
        candidates = range(boundaries[-1] + 1, len(sizes) - (tp - r) + 1)
        boundaries.append(min(candidates, key=lambda i: abs(prefix[i] - target)))
    boundaries.append(len(sizes))
    return boundaries[rank], boundaries[rank + 1]


class EngramHasher:
    """Host-side n-gram buckets for every Engram layer."""

    def __init__(self, config: HYV4FlashTextConfig) -> None:
        self.layer_ids = tuple(config.engram_layer_ids or ())
        self.max_ngram = config.engram_max_ngram_size
        self.heads = config.engram_n_head_per_ngram
        self.pad_token_id = config.engram_pad_id
        self.vocab_size = config.vocab_size
        self.seed = config.engram_seed
        groups = config.engram_layer_head_vocab_sizes
        self.sizes = [
            [p for order in groups.get(str(i), groups.get(i)) for p in order]
            for i in self.layer_ids
        ]
        self.primes = np.array(self.sizes, dtype=np.int64)
        self.offsets = np.array(
            [np.cumsum([0, *sizes[:-1]]) for sizes in self.sizes], dtype=np.int64
        )
        self.token_map: np.ndarray | None = None
        self.multipliers: np.ndarray | None = None
        self.pad_id = 0

    def load_lookup(self, lookup: np.ndarray) -> None:
        lookup = np.asarray(lookup, dtype=np.int64)
        if self.token_map is not None:
            if not np.array_equal(self.token_map[: lookup.shape[0]], lookup):
                raise ValueError("Engram layers must share the same token map")
            return
        compressed = int(lookup.max()) + 1
        pad = int(lookup[self.pad_token_id])
        token_map = np.full(self.vocab_size, pad, dtype=np.int64)
        token_map[: lookup.shape[0]] = lookup
        self.token_map = token_map
        self.pad_id = pad
        bound = max(1, (np.iinfo(np.int64).max // compressed) // 2)
        self.multipliers = np.stack(
            [
                np.random.default_rng(self.seed + 10007 * layer).integers(
                    0, bound, size=self.max_ngram, dtype=np.int64
                )
                * 2
                + 1
                for layer in self.layer_ids
            ]
        )

    @property
    def ready(self) -> bool:
        return self.token_map is not None

    def token_terms(self) -> np.ndarray:
        """`[layers, vocab]` int64: each token's own term of every n-gram
        hash ending at it, `token_map[id] * multiplier[0]` (wrapping)."""
        assert self.token_map is not None and self.multipliers is not None
        with np.errstate(over="ignore"):
            return self.token_map[None, :] * self.multipliers[:, :1]

    def partials(self, history: np.ndarray) -> np.ndarray:
        """The terms of every n-gram hash but the newest token's, XORed.

        Args:
            history: `[T, max_ngram - 1]` int64 ids at positions `p-1, p-2,
                ...`; `-1` where the position is before the sequence start.

        Returns:
            `[T, layers * orders]` int64; `token_terms()[l, id_p] ^
            partials[:, l * orders + o]` is `buckets`' rolling hash of order
            `o + 2` in layer `l`.
        """
        assert self.token_map is not None and self.multipliers is not None
        blocked = np.logical_or.accumulate(
            (history < 0) | (history >= self.vocab_size), axis=1
        )
        source = self.token_map[np.clip(history, 0, self.vocab_size - 1)]
        value = np.where(blocked, self.pad_id, source)
        with np.errstate(over="ignore"):
            rolling = np.bitwise_xor.accumulate(
                value[None] * self.multipliers[:, None, 1:], axis=2
            )  # [layers, T, orders]
        return rolling.transpose(1, 0, 2).reshape(history.shape[0], -1)

    def buckets(self, history: np.ndarray) -> np.ndarray:
        """Global buckets of each token's n-grams.

        Args:
            history: `[T, max_ngram]` int64 ids at positions `p, p-1, ...`;
                `-1` where the position is before the sequence start.

        Returns:
            `[layers, T, (max_ngram - 1) * heads]` int64 buckets, `-1` for
            tokens that get none.
        """
        assert self.token_map is not None and self.multipliers is not None
        own = history[:, 0]
        skip = (own < 0) | (own >= self.vocab_size) | (own == self.pad_token_id)
        # A missing id blocks itself and every older position of the n-gram.
        blocked = np.logical_or.accumulate(
            (history < 0) | (history >= self.vocab_size), axis=1
        )
        source = self.token_map[np.clip(history, 0, self.vocab_size - 1)]
        value = np.where(blocked, self.pad_id, source)
        layers, orders = len(self.layer_ids), self.max_ngram - 1
        with np.errstate(over="ignore"):
            # `[layers, T, max_ngram]` rolling XOR hash, int64 wrapping.
            rolling = np.bitwise_xor.accumulate(
                value[None] * self.multipliers[:, None, :], axis=2
            )
        primes = self.primes.reshape(layers, 1, orders, self.heads)
        offsets = self.offsets.reshape(layers, 1, orders, self.heads)
        out = np.mod(rolling[:, :, 1:, None], primes) + offsets
        out = out.reshape(layers, history.shape[0], orders * self.heads)
        out[:, skip, :] = -1
        return out


def node_local_buffer(nbytes: int) -> mmap.mmap:
    """Anonymous host memory placed on the NUMA node of this worker's chip.

    The explicit memory policy also keeps the kernel's automatic NUMA
    balancing, which moves only pages under the default policy, from
    migrating the pages while the hook gathers from them: on a v6e-8 such
    migrations stalled one rank's prefill gathers for up to 100 ms.
    Without a single chip node, or off Linux, the memory keeps the default
    policy.
    """
    buf = mmap.mmap(-1, nbytes, flags=mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS)
    nodes = {node for node, _ in cpu_pinning.my_chip_devices() if node >= 0}
    nr = _SYS_MBIND.get(platform.machine())
    if len(nodes) != 1 or nr is None or nbytes == 0:
        return buf
    (node,) = nodes
    mask = ctypes.c_ulong(1 << node)
    libc = ctypes.CDLL(None, use_errno=True)
    addr = ctypes.addressof(ctypes.c_char.from_buffer(buf))
    # mbind(addr, len, mode, nodemask, maxnode, flags), before the first touch.
    if libc.syscall(
        nr,
        ctypes.c_void_p(addr),
        ctypes.c_ulong(nbytes),
        _MPOL_PREFERRED,
        ctypes.byref(mask),
        ctypes.c_ulong(64),
        0,
    ):
        logger.warning_once(
            "Hy4-Flash: mbind of the Engram tables failed (errno %d)",
            ctypes.get_errno(),
        )
    return buf


class HostEngramTable:
    """One Engram layer's local table rows in host memory."""

    def __init__(self, sizes: Sequence[int], dim: int) -> None:
        tp = get_tensor_model_parallel_world_size()
        self.head_start, self.head_end = head_range(
            sizes, tp, get_tensor_model_parallel_rank()
        )
        self.vocab_start = int(sum(sizes[: self.head_start]))
        self.vocab_end = int(sum(sizes[: self.head_end]))
        self.num_embeddings = int(sum(sizes))
        self.dim = dim
        self.rows: torch.Tensor | None = None
        self._rows_np: np.ndarray | None = None
        self._buffer: mmap.mmap | None = None

    @property
    def num_local_heads(self) -> int:
        return self.head_end - self.head_start

    def load(self, value: torch.Tensor) -> None:
        if tuple(value.shape) != (self.num_embeddings, self.dim):
            raise ValueError(f"Invalid Engram table shape {tuple(value.shape)}")
        if value.dtype != torch.bfloat16:
            raise ValueError(f"Only bf16 Engram tables are supported: {value.dtype}")
        local = value[self.vocab_start : self.vocab_end]
        self._buffer = node_local_buffer(local.numel() * local.element_size())
        self.rows = torch.frombuffer(self._buffer, dtype=local.dtype).view(local.shape)
        self.rows.copy_(local)
        self._rows_np = None

    def gather(self, buckets: np.ndarray, out: torch.Tensor) -> None:
        """Rows of `buckets` (`[T, all heads]`) for the local heads into
        `out` (`[T, local_heads * dim]`, host); missing rows are zero."""
        assert self.rows is not None
        if self._rows_np is None:
            # NumPy has no bf16: move the rows as their int16 bit patterns.
            self._rows_np = self.rows.view(torch.int16).numpy()
        local = buckets[:, self.head_start : self.head_end]
        found = local >= 0
        rows = self._rows_np[np.where(found, local - self.vocab_start, 0)]
        rows[~found] = 0
        out.view(torch.int16).numpy()[:] = rows.reshape(local.shape[0], -1)


@functools.cache
def _project_op(head_dim: int):
    """The Engram projection op (`engram_kernel.engram_project`) for
    `head_dim`-lane heads."""

    def run(
        rows: jax.Array,
        lookup_norm: jax.Array,
        weight: jax.Array,
        bias: jax.Array,
        indices: jax.Array,
    ) -> jax.Array:
        return engram_kernel.engram_project(
            rows, lookup_norm, weight, bias, indices, head_dim=head_dim, eps=_FP32_EPS
        )

    op = pallas.jax_op(f"pallas::hy4_flash_engram_project_h{head_dim}", run)
    op.register_fake(
        lambda rows, lookup_norm, weight, *args: rows.new_empty(
            rows.shape[0], weight.shape[1]
        )
    )
    return op


@functools.cache
def _update_op(out_norm_eps: float):
    """The Engram update op (`engram_kernel.engram_update`), after adding the
    previous block's output normalized with epsilon `out_norm_eps`."""

    def run(
        hidden: jax.Array,
        out: jax.Array,
        post: jax.Array,
        out_norm: jax.Array,
        proj: jax.Array,
        live: jax.Array,
        key_norm: jax.Array,
        query_norm: jax.Array,
        hc_scale: jax.Array,
        gamma: jax.Array,
        indices: jax.Array,
    ) -> jax.Array:
        return engram_kernel.engram_update(
            hidden,
            out,
            post,
            out_norm,
            proj,
            live,
            key_norm,
            query_norm,
            hc_scale,
            gamma,
            indices,
            eps=_FP32_EPS,
            out_norm_eps=out_norm_eps,
        )

    key = f"pallas::hy4_flash_engram_update_e{out_norm_eps:.3g}"
    op = pallas.jax_op(key.replace(".", "p").replace("-", "m"), run)
    op.register_fake(lambda hidden, *args: torch.empty_like(hidden))
    return op


class FlashEngram(nn.Module):
    """Device side of one Engram layer: normalize, project, gated update."""

    def __init__(
        self,
        config: HYV4FlashTextConfig,
        sizes: Sequence[int],
        prefix: str,
    ) -> None:
        super().__init__()
        self.prefix = prefix
        self.hidden_size = config.hidden_size
        self.hc_mult = config.hc_mult
        head_dim = config.engram_n_embed_per_ngram // config.engram_n_head_per_ngram
        self.table = HostEngramTable(sizes, head_dim)
        self.head_dim = head_dim
        local_heads = self.table.num_local_heads
        self.local_width = local_heads * head_dim
        self.total_width = len(sizes) * head_dim
        self.rank = get_tensor_model_parallel_rank()
        hidden, hc = self.hidden_size, self.hc_mult

        def param(*shape: int) -> nn.Parameter:
            return nn.Parameter(
                torch.zeros(shape, dtype=torch.bfloat16), requires_grad=False
            )

        # `[in, out]`: the keys then the value along the 128-lane dimension,
        # which the local heads' width (192 on 8 chips) would not fill.
        self.proj_weight = param(self.local_width, (hc + 1) * hidden)
        self.proj_bias = param(hc + 1, hidden)
        # Flat, each head's `head_dim` values in turn: the layers' copies
        # stack into rows of this chip's width, which the kernel reads.
        self.lookup_norm_weight = param(self.local_width)
        self.key_norm_weight = param(hc, hidden)
        self.query_norm_weight = param(hc, hidden)
        self.hc_scale_weight = param(hc, hidden)
        self.unified_pre_gamma = param(hidden)
        self._project_op = _project_op(head_dim)
        self._update_op = _update_op(float(config.rms_norm_eps))

    def load_weight(self, name: str, value: torch.Tensor) -> bool:
        """Load one checkpoint tensor (`name` relative to `engram_layer.`).

        Returns False for a tensor this rank does not keep.
        """
        if name == "multi_head_embedding.embedding.weight":
            self.table.load(value)
            return True
        family, _, rest = name.partition(".")
        hc = self.hc_mult
        targets = {
            "key_projs": "proj",
            "value_proj": "proj",
            "norm_key": "key_norm_weight",
            "norm_query": "query_norm_weight",
            "unified_per_hc_scales": "hc_scale_weight",
            "lookup_per_head_norms": "lookup_norm_weight",
        }
        if family == "unified_pre_gamma":
            self.unified_pre_gamma.data.copy_(value.to(torch.bfloat16))
            return True
        if family not in targets:
            raise ValueError(f"Unknown Engram weight {name}")
        if family == "value_proj":
            index, leaf = hc, rest
        else:
            number, _, leaf = rest.partition(".")
            index = int(number)
        if family in ("key_projs", "value_proj"):
            if leaf == "weight":
                if tuple(value.shape) != (self.hidden_size, self.total_width):
                    raise ValueError(f"Engram projection shape {tuple(value.shape)}")
                start = self.table.head_start * self.head_dim
                columns = slice(
                    index * self.hidden_size, (index + 1) * self.hidden_size
                )
                self.proj_weight.data[:, columns].copy_(
                    value[:, start : start + self.local_width].T.to(torch.bfloat16)
                )
            else:
                bias = value if self.rank == 0 else torch.zeros_like(value)
                self.proj_bias.data[index].copy_(bias.to(torch.bfloat16))
            return True
        if family == "lookup_per_head_norms":
            if not self.table.head_start <= index < self.table.head_end:
                return False
            start = (index - self.table.head_start) * self.head_dim
            lanes = self.lookup_norm_weight.data[start : start + self.head_dim]
            lanes.copy_(value.to(torch.bfloat16))
            return True
        getattr(self, targets[family]).data[index].copy_(value.to(torch.bfloat16))
        return True

    def densify(self) -> None:
        """Rebuild each parameter as one dense device buffer.

        `load_weight` fills them row by row; on TPU that leaves each one a
        strided view, which the runtime re-materializes before every forward.
        """
        for param in self.parameters():
            param.data = param.data.cpu().to(param.device)

    def forward(
        self,
        hidden: torch.Tensor,
        pending: tuple[torch.Tensor, torch.Tensor, nn.Module],
        rows: torch.Tensor,
        live: torch.Tensor,
    ) -> torch.Tensor:
        """The streams after adding `pending` and the gated update.

        Args:
            hidden: `[T, hc * hidden]` iHC residual streams.
            pending: The previous block's output before its RMSNorm, its
                post gates `[T, hc]` and that RMSNorm (its `weight`).
            rows: `[T, local_heads * head_dim]` table rows the runner hook
                gathered (zero for missing buckets).
            live: `[T, 1]`, 1 for tokens that have buckets, else 0.
        """
        # The layer's small weights as their banks' stacks and its indices.
        (lookup_norm, bias), indices = stacked_entries(
            rows.device, (self, "lookup_norm_weight"), (self, "proj_bias")
        )
        proj = self._project_op(rows, lookup_norm, self.proj_weight, bias, indices)
        proj = tensor_model_parallel_all_reduce(proj)
        out, post, out_norm = pending
        stacks, indices = stacked_entries(
            hidden.device,
            (out_norm, "weight"),
            (self, "key_norm_weight"),
            (self, "query_norm_weight"),
            (self, "hc_scale_weight"),
            (self, "unified_pre_gamma"),
        )
        out_norm_weight, *stacks = stacks
        return self._update_op(
            hidden, out, post, out_norm_weight, proj, live, *stacks, indices
        )
