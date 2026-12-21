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
"""The SparseCore compaction of DSA verify windows' selected KV groups: the
compact pages and words against the selections, and the verify attention
over them against the attention over the caches."""

import functools

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from vllm_torchtpu.kernels.hy_v4_flash import dsa_compact_sc, mla
from vllm_torchtpu.kernels.sparse_core.support import get_sparse_core_info

pytestmark = pytest.mark.tpu_test

PAGE = 512
GPP = PAGE // 4
PPS = 8
SLOTS = 8
Q = 6
HEADS = 4
BUDGET = 511
WIDTH = PPS * PAGE // 128
TOKENS = 64
MAX_PAGES = 24
# A decode, three verify windows (one across a page edge, one whose first
# query starts a group, one short of the budget), then a prefill chunk.
REQUESTS = [(900, 1), (3500, Q), (2053, Q), (1201, Q), (700, 20)]
DISTRIBUTION = [1, 4, 5]


class _Batch:
    def __init__(self, seed):
        rng = np.random.default_rng(seed)
        self.rng = rng
        self.seq = np.zeros(SLOTS, np.int32)
        self.starts = np.zeros(SLOTS + 1, np.int32)
        for i, (kv, q) in enumerate(REQUESTS):
            self.seq[i] = kv
            self.starts[i + 1] = self.starts[i] + q
        self.starts[len(REQUESTS) + 1 :] = self.starts[len(REQUESTS)]
        pages = SLOTS * PPS + 1
        self.tables = rng.permutation(pages)[: SLOTS * PPS].reshape(SLOTS, PPS)
        # Valid FP8 bytes (below the 0x7F NaN pattern); random enough that a
        # group's 2 KiB identify it among the compact pages.
        self.nope = rng.integers(0, 120, (pages, PAGE, 4, 128), dtype=np.uint8)
        self.rope = rng.integers(0, 120, (pages, GPP, 4, 128), dtype=np.uint8)
        self.rope[..., 64:] = 0
        self.selections = {}
        bits = np.zeros((TOKENS, 1, WIDTH), np.uint32)
        for i, (kv, q) in enumerate(REQUESTS):
            shared = rng.choice(kv // 4, size=min(300, (kv - q) // 4), replace=False)
            for j in range(q):
                t, pos = self.starts[i] + j, kv - q + j
                rest = rng.choice(pos // 4, size=min(BUDGET, pos // 4), replace=False)
                chosen = np.unique(np.concatenate([shared[shared < pos // 4], rest]))
                chosen = set(chosen[rng.permutation(len(chosen))][:BUDGET].tolist())
                chosen.add(pos // 4)
                self.selections[t] = chosen
                for c in chosen:
                    bits[t, 0, c // 32] |= np.uint32(1 << (c % 32))
        self.words = jnp.asarray(bits.view(np.int32))
        self.meta = [
            jnp.asarray(self.seq),
            jnp.asarray(self.tables.reshape(-1).astype(np.int32)),
            jnp.asarray(self.starts),
            jnp.asarray(DISTRIBUTION, jnp.int32),
        ]

    def cache_group(self, slot, g):
        return int(self.tables[slot, g * 4 // PAGE]) * GPP + g % GPP

    def compact(self):
        info = get_sparse_core_info()
        return jax.jit(
            functools.partial(
                dsa_compact_sc.compact_verify_groups,
                verify_q_len=Q,
                bkv=PAGE,
                stage_pages=MAX_PAGES,
                sc_info=info,
            )
        )(
            self.words,
            self.meta[0],
            self.meta[1],
            self.meta[2],
            self.meta[3],
            jnp.asarray(self.nope),
            jnp.asarray(self.rope),
        )


@pytest.fixture
def force_compaction(monkeypatch):
    monkeypatch.setattr(dsa_compact_sc, "_FIXED_BLOCKS", -(10**6))


def test_compacts_each_windows_union_with_its_own_groups_last(force_compaction):
    batch = _Batch(0)
    out, use = batch.compact()
    assert bool(use)
    nope, rope = np.asarray(out.cache_nope), np.asarray(out.cache_rope)
    words = np.asarray(out.words).view(np.uint32)
    tables = np.asarray(out.block_tables).reshape(SLOTS, -1)
    for slot in range(DISTRIBUTION[0], DISTRIBUTION[1]):
        kv, _ = REQUESTS[slot]
        p0 = kv - Q
        rows = range(batch.starts[slot], batch.starts[slot + 1])
        union = set().union(*(batch.selections[t] for t in rows))
        context = sorted(g for g in union if g < p0 // 4)
        own = list(range(p0 // 4, (kv - 1) // 4 + 1))
        n = len(context) + len(own)
        assert int(out.seq_lens[slot]) == 4 * (n - 1) + (kv - 1) % 4 + 1
        flat_nope = batch.nope.reshape(-1, 4, 4, 128)
        flat_rope = batch.rope.reshape(-1, 4, 128)
        dummy = batch.cache_group(slot, 0)
        order = []
        for k in range(-(-4 * n // PAGE) * PAGE // 4):
            page, at = tables[slot, k * 4 // PAGE], (k * 4) % PAGE
            got_nope, got_rope = nope[page, at : at + 4], rope[page, at // 4]
            if k >= n:
                # Past the union, up to its KV block's end: the dummy group.
                np.testing.assert_array_equal(got_nope, flat_nope[dummy])
                np.testing.assert_array_equal(got_rope, flat_rope[dummy])
                continue
            matches = [
                g
                for g in context + own
                if (flat_nope[batch.cache_group(slot, g)] == got_nope).all()
            ]
            assert len(matches) == 1, (slot, k)
            order.append(matches[0])
            np.testing.assert_array_equal(
                got_rope, flat_rope[batch.cache_group(slot, matches[0])]
            )
        assert sorted(order[: len(context)]) == context
        assert order[len(context) :] == own
        for t in rows:
            for k, g in enumerate(order):
                bit = (words[t, 0, k // 32] >> np.uint32(k % 32)) & 1
                assert bit == (g in batch.selections[t]), (t, k, g)


def _attention(batch, stages):
    rng = np.random.default_rng(7)
    q_nope = jnp.asarray(rng.standard_normal((TOKENS, HEADS, 512)) * 0.05, jnp.bfloat16)
    q_pe = jnp.asarray(rng.standard_normal((TOKENS, HEADS, 64)) * 0.05, jnp.bfloat16)
    sinks = jnp.asarray(rng.standard_normal((HEADS, 3)), jnp.float32)

    def attend(nope, rope, words, seq_lens, tables, starts, distribution):
        compact_verify = None
        if stages:
            compact_verify = functools.partial(
                dsa_compact_sc.attend_compacted,
                words=words,
                seq_lens=seq_lens,
                block_tables=tables,
                query_start_loc=starts,
                distribution=distribution,
                cache_nope=nope,
                cache_rope=rope,
                verify_q_len=Q,
                bkv=PAGE,
                stage_pages=MAX_PAGES,
                stages=stages,
                sc_info=get_sparse_core_info(),
            )
        return mla.hy4_flash_mla(
            q_nope,
            q_pe,
            nope,
            rope,
            seq_lens,
            tables,
            starts,
            distribution,
            sinks,
            jnp.asarray([1], jnp.int32),
            words,
            window=None,
            sm_scale=0.0625,
            decode_bkv=PAGE,
            prefill_bkv=PAGE,
            verify_bq=8,
            compact_verify=compact_verify,
        )

    out = jax.jit(attend)(
        jnp.asarray(batch.nope), jnp.asarray(batch.rope), batch.words, *batch.meta
    )
    return np.asarray(out, np.float32)


@pytest.mark.parametrize(
    "forced,stages,split",
    [
        (True, 1, False),
        (True, 2, False),
        (True, 2, True),
        (False, 1, False),
        (False, 2, False),
    ],
    ids=["one", "two-in-one-run", "two-runs", "one-gated-off", "two-gated-off"],
)
def test_verify_attention_over_compact_pages_matches_the_caches(
    forced, stages, split, monkeypatch
):
    if forced:
        monkeypatch.setattr(dsa_compact_sc, "_FIXED_BLOCKS", -(10**6))
    if split:
        monkeypatch.setattr(dsa_compact_sc, "_RUN_BLOCKS", -(10**3))
    batch = _Batch(1)
    # These contexts are too short for the compaction to pay.
    assert bool(batch.compact()[1]) == forced
    want = _attention(batch, 0)
    got = _attention(batch, stages)
    verify = slice(batch.starts[DISTRIBUTION[0]], batch.starts[DISTRIBUTION[1]])
    rest = np.ones(TOKENS, bool)
    rest[verify] = False
    np.testing.assert_array_equal(got[rest], want[rest])
    if forced:
        a, b = got[verify], want[verify]
        assert np.linalg.norm(a - b) / np.linalg.norm(b) < 2e-3
        np.testing.assert_allclose(a, b, rtol=2e-2, atol=2e-2 * np.abs(b).max())
    else:
        np.testing.assert_array_equal(got[verify], want[verify])
