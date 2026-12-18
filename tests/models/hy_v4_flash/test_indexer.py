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
"""Hy4-Flash IndexPool and window selection against a loop reference.

The reference follows upstream vLLM's `hy_v4_flash` Triton kernels one token
at a time: butterfly FWHT, per-group pooling from the full key history, a
scan over the visible groups and an explicit tail.
"""

import jax
import jax.numpy as jnp
import ml_dtypes
import numpy as np
import pytest

from vllm_torchtpu.models.hy_v4_flash import indexer as indexpool

RATIO = 4
BLOCK = 16
THETA = 10000.0
EPS = 1e-5
HEADS = 4


def _bf16(x):
    return np.asarray(x, np.float32).astype(ml_dtypes.bfloat16).astype(np.float32)


def _fwht(v):
    v = v.copy()
    h = 1
    while h < v.shape[-1]:
        v = v.reshape(*v.shape[:-1], -1, 2, h)
        a, b = v[..., 0, :].copy(), v[..., 1, :].copy()
        v[..., 0, :], v[..., 1, :] = a + b, a - b
        v = v.reshape(*v.shape[:-3], -1)
        h *= 2
    return v


def _ref_quant(x, pos):
    """RoPE lanes 64.., Hadamard, power-of-two FP8 (upstream reference)."""
    x = _bf16(x)
    inv = THETA ** (-np.arange(0, 64, 2, dtype=np.float32) / 64)
    f = np.float32(pos) * inv
    even, odd = x[64::2], x[65::2]
    r0 = _bf16(even * np.cos(f) - odd * np.sin(f))
    r1 = _bf16(odd * np.cos(f) + even * np.sin(f))
    y = _fwht(np.concatenate([x[:64], r0, r1])) / np.sqrt(128)
    scale = 2.0 ** np.ceil(np.log2(max(np.abs(y).max(), 1e-4) / 448.0))
    q = np.clip(y / scale, -448, 448).astype(ml_dtypes.float8_e4m3fn)
    return q.astype(np.float32), np.float32(scale)


def _ref_pool(keys, w, ape, norm):
    raw = keys.astype(np.float32)  # [4, 128]
    proj = raw @ w.T
    value, gate = proj[:, :128], proj[:, 128:] + ape
    weight = np.exp(gate - gate.max(0)) / np.exp(gate - gate.max(0)).sum(0)
    pooled = (weight * value).sum(0)
    pooled = pooled / np.sqrt((pooled**2).mean() + EPS) * norm
    return _bf16(pooled)


def _ref_select(q, hw, history_keys, pos, w, ape, norm, budget):
    upper = pos // RATIO
    q8, qs = zip(*(_ref_quant(q[h], pos) for h in range(HEADS)))
    weights = hw * HEADS**-0.5 * 128**-0.5 * np.array(qs)
    scores = []
    for g in range(upper):
        pooled = _ref_pool(history_keys[g * 4 : g * 4 + 4], w, ape, norm)
        k8, ks = _ref_quant(pooled, g * 4)
        dots = np.array([q8[h] @ k8 for h in range(HEADS)]) * ks
        scores.append(float((weights * np.maximum(dots, 0)).sum()))
    chosen = sorted(np.argsort(-np.array(scores), kind="stable")[:budget].tolist())
    tokens = [g * 4 + m for g in chosen for m in range(4)]
    tokens += list(range(upper * 4, pos + 1))
    return tokens


@pytest.mark.parametrize("group_topk", [3, 64])
def test_indexpool_matches_reference_over_two_steps(group_topk):
    rng = np.random.default_rng(0)
    width = group_topk * RATIO
    num_seqs, pages = 3, 8
    num_blocks = 12
    w = rng.normal(size=(256, 128)).astype(np.float32) * 0.1
    ape = rng.normal(size=(RATIO, 128)).astype(np.float32)
    norm = rng.normal(size=128).astype(np.float32)
    lengths = [41, 11]
    keys = [_bf16(rng.normal(size=(n, 128))) for n in lengths]
    tables = np.full((num_seqs, pages), num_blocks, np.int32)
    tables[0, :3] = [5, 2, 9]
    tables[1, :1] = [7]
    raw = jnp.zeros((num_blocks + 1, BLOCK, 128), jnp.bfloat16)
    pool = jnp.zeros((num_blocks + 1, BLOCK // RATIO, 128), jnp.bfloat16)
    # Step 1 prefills 38 and 10 tokens; step 2 adds 3 and 1.
    for chunks in ([(0, 38), (0, 10)], [(38, 41), (10, 11)]):
        counts = [b - a for a, b in chunks]
        total = sum(counts)
        num_tokens = total + 5  # padded
        qsl = np.array([0, counts[0], total, total], np.int32)
        seq_lens = np.array([chunks[0][1], chunks[1][1], 0], np.int32)
        q = _bf16(rng.normal(size=(num_tokens, HEADS, 128)))
        hw = rng.normal(size=(num_tokens, HEADS)).astype(np.float32)
        tok = np.zeros((num_tokens, 128), np.float32)
        tok[: counts[0]] = keys[0][chunks[0][0] : chunks[0][1]]
        tok[counts[0] : total] = keys[1][chunks[1][0] : chunks[1][1]]
        out, raw, pool = jax.jit(
            indexpool.make_indexpool_fn(
                theta=THETA,
                eps=EPS,
                group_topk=group_topk,
                width=width,
                chunk_tokens=8,
            )
        )(
            jnp.asarray(q, jnp.bfloat16),
            jnp.asarray(hw),
            jnp.asarray(tok, jnp.bfloat16),
            jnp.asarray(seq_lens),
            jnp.asarray(tables.reshape(-1)),
            jnp.asarray(qsl),
            jnp.asarray([0, 0, 2], jnp.int32),
            raw,
            pool,
            jnp.asarray(w),
            jnp.asarray(ape),
            jnp.asarray(norm),
        )
        out = np.asarray(out)
        token = 0
        for req, (a, b) in enumerate(chunks):
            for pos in range(a, b):
                expected = _ref_select(
                    q[token],
                    hw[token],
                    keys[req],
                    pos,
                    w,
                    ape,
                    norm,
                    group_topk - 1,
                )
                row = out[token]
                got = row[row >= 0].tolist()
                assert got == expected, (req, pos)
                assert (row[len(got) :] == -1).all()
                token += 1
        # Padding rows attend to position 0 only.
        assert (out[total:, 0] == 0).all() and (out[total:, 1:] == -1).all()


def test_window_indices():
    seq_lens = jnp.asarray([700, 3, 0], jnp.int32)
    qsl = jnp.asarray([0, 2, 5, 5], jnp.int32)
    out = np.asarray(
        indexpool.window_topk(
            seq_lens,
            qsl,
            jnp.asarray([0, 0, 2], jnp.int32),
            num_tokens=8,
            window=512,
        )
    )
    assert out[0, 0] == 698 - 511 and out[0, 511] == 698
    assert out[1, 0] == 699 - 511 and out[1, 511] == 699
    assert out[2].tolist()[:2] == [0, -1]
    assert out[4].tolist()[:4] == [0, 1, 2, -1]
    assert (out[5:, 0] == 0).all() and (out[5:, 1:] == -1).all()
