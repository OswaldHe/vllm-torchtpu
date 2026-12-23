#!/usr/bin/env python3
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
"""Retrain Hy4-Flash DFly's hidden correction on the drafter's own slot states.

A server with `TPU_HY4_DFLY_DUMP=PREFIX` (and `TPU_HY4_DFLY_SKIP_DRAFTS=1`)
appends every drafted row's slot states and drafts to PREFIX.bin and
PREFIX.idx. This script rebuilds each request's tokens from its steps (the
bonus token at each anchor, then the drafts the next anchor shows were
accepted), and trains only the correction: draft `k` is the LM head's argmax
at slot `k`'s state, corrected with the embedding of the token before it. The
previous token is the target's (teacher forcing): while a step's drafts are
right that is what the drafter reads, so a step's accepted drafts are its
leading correct slots. The drafter layers, the embedding and the LM head stay
frozen. The output is a `TPU_HY4_DFLY_WEIGHTS` file for the same block size.

Requests whose id hashes to 0 mod 10 are held out; the script prints their
accepted drafts per step before and after training. Runs on one chip:

  TPU_VISIBLE_CHIPS=0 TPU_PROCESS_BOUNDS=1,1,1 TPU_CHIPS_PER_PROCESS_BOUNDS=1,1,1 \\
  python scripts/hy4_flash_train_dfly_correction.py --checkpoint DIR \\
      --dump PREFIX [PREFIX ...] --out correction.safetensors
"""

from __future__ import annotations

import argparse
import json
import os
import zlib

import jax
import jax.numpy as jnp
import numpy as np
import optax
import safetensors.flax
from safetensors import safe_open

PREFIX = "model.dfly_layers.hidden_correction."
NAMES = {
    "gate": "gate_proj",
    "up": "up_proj",
    "down": "down_proj",
    "hn": "hidden_norm",
    "en": "embed_norm",
}


def load_dump(prefix: str, hidden: int):
    """Request ids, anchors, bonus tokens, drafts `[rows, K]` and slot states
    `[rows, slots, hidden]` (int16 bits of bf16)."""
    with open(prefix + ".idx") as f:
        lines = [line.split() for line in f]
    reqs = [x[0] for x in lines]
    anchors = np.array([int(x[1]) for x in lines])
    bonus = np.array([int(x[2]) for x in lines])
    drafts = np.array([[int(t) for t in x[3].split(",")] for x in lines], np.int32)
    states = np.fromfile(prefix + ".bin", dtype=np.int16)
    slots = states.size // (len(lines) * hidden)
    assert states.size == len(lines) * slots * hidden, prefix
    return reqs, anchors, bonus, drafts, states.reshape(len(lines), slots, hidden)


def teacher_labels(reqs, anchors, bonus, drafts, slots: int):
    """`prev`, `label`: `[rows, slots]` int32, -1 where the request's tokens
    aren't known (after its last step, or warm-up requests "__...")."""
    prev = np.full((len(reqs), slots), -1, np.int32)
    label = np.full((len(reqs), slots), -1, np.int32)
    by_request: dict[str, list[int]] = {}
    for i, req in enumerate(reqs):
        if not req.startswith("__"):
            by_request.setdefault(req, []).append(i)
    for rows in by_request.values():
        steps = np.diff(anchors[rows])
        if np.any(steps <= 0) or np.any(steps - 1 > drafts.shape[1]):
            continue  # Preempted or restarted: drop the request.
        tokens = {}
        for s, i in enumerate(rows):
            tokens[anchors[i]] = bonus[i]
            if s + 1 < len(rows):
                for j in range(1, int(steps[s])):
                    tokens[anchors[i] + j] = drafts[i, j - 1]
        last = anchors[rows[-1]]
        for i in rows:
            for j in range(1, min(slots, last - anchors[i]) + 1):
                prev[i, j - 1] = tokens[anchors[i] + j - 1]
                label[i, j - 1] = tokens[anchors[i] + j]
    return prev, label


def checkpoint_tensor(checkpoint: str, name: str) -> jax.Array:
    with open(os.path.join(checkpoint, "model.safetensors.index.json")) as f:
        index = json.load(f)
    with safe_open(os.path.join(checkpoint, index["weight_map"][name]), "flax") as f:
        return f.get_tensor(name)


def rms_norm(x, weight, eps):
    x = x.astype(jnp.float32)
    x = x * jax.lax.rsqrt(jnp.mean(x * x, -1, keepdims=True) + eps)
    return x.astype(jnp.bfloat16) * weight.astype(jnp.bfloat16)


def correct(p, h, e, eps):
    """`DFlyHiddenCorrection` in bf16 like the server, f32 out."""

    def dot(x, w):
        return jnp.dot(x, w.astype(jnp.bfloat16).T, preferred_element_type=jnp.float32)

    c = jnp.concatenate([rms_norm(h, p["hn"], eps), rms_norm(e, p["en"], eps)], -1)
    a = (jax.nn.silu(dot(c, p["gate"])) * dot(c, p["up"])).astype(jnp.bfloat16)
    return h.astype(jnp.float32) + dot(a, p["down"]).astype(jnp.bfloat16)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--checkpoint", required=True, help="Hy4-Flash checkpoint dir")
    ap.add_argument("--dump", nargs="+", required=True, help="TPU_HY4_DFLY_DUMP")
    ap.add_argument("--out", required=True, help="the TPU_HY4_DFLY_WEIGHTS file")
    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--lr", type=float, default=1.5e-4)
    ap.add_argument("--batch", type=int, default=4096, help="slots per step")
    args = ap.parse_args()

    with open(os.path.join(args.checkpoint, "config.json")) as f:
        config = json.load(f)
    text = config.get("text_config", config)
    hidden, eps = text["hidden_size"], text["rms_norm_eps"]
    reqs, prev, label, states = [], [], [], []
    for prefix in args.dump:
        r, a, b, d, s = load_dump(prefix, hidden)
        p, lab = teacher_labels(r, a, b, d, s.shape[1])
        reqs += r
        prev.append(p)
        label.append(lab)
        states.append(s)
    prev, label = np.concatenate(prev), np.concatenate(label)
    states = np.concatenate(states) if len(states) > 1 else states[0]
    slots = states.shape[1]
    held_out = np.array([zlib.crc32(r.encode()) % 10 == 0 for r in reqs])
    known = label[:, 0] >= 0
    train_rows = np.nonzero(known & ~held_out)[0]
    val_rows = np.nonzero(held_out & (label >= 0).all(1))[0]
    print(
        f"{len(reqs)} rows of {slots} slots: {len(train_rows)} to train on, "
        f"{len(val_rows)} held out",
        flush=True,
    )

    embed = checkpoint_tensor(args.checkpoint, "model.embed_tokens.weight")
    head = checkpoint_tensor(args.checkpoint, "lm_head.weight")
    params = {
        k: checkpoint_tensor(args.checkpoint, f"{PREFIX}{n}.weight").astype(jnp.float32)
        for k, n in NAMES.items()
    }

    def logits(p, x16, pv):
        h = jax.lax.bitcast_convert_type(x16, jnp.bfloat16)
        y = correct(p, h, embed[jnp.maximum(pv, 0)], eps).astype(jnp.bfloat16)
        return jnp.einsum("bkh,vh->bkv", y, head, preferred_element_type=jnp.float32)

    @jax.jit
    def predict(p, x16, pv):
        return jnp.argmax(logits(p, x16, pv), -1).astype(jnp.int32)

    def accepted(p) -> float:
        """Mean leading correct slots of the held-out steps."""
        right = []
        for s in range(0, len(val_rows), 512):
            rows = np.pad(val_rows[s : s + 512], (0, 512), mode="edge")[:512]
            got = np.asarray(predict(p, states[rows], prev[rows]))
            right.append((got == label[rows])[: len(val_rows[s : s + 512])])
        return float(np.cumprod(np.concatenate(right), 1).sum(1).mean())

    print(f"held out, accepted drafts a step: base {accepted(params):.3f}", flush=True)
    rows_per_step = args.batch // slots
    per_epoch = len(train_rows) // rows_per_step
    steps = int(per_epoch * args.epochs)
    schedule = optax.warmup_cosine_decay_schedule(
        0.0, args.lr, min(100, steps // 10), steps
    )
    opt = optax.chain(
        optax.clip_by_global_norm(1.0), optax.adamw(schedule, weight_decay=0.0)
    )
    opt_state = opt.init(params)

    @jax.jit
    def step(p, opt_state, x16, pv, y):
        def loss_fn(p):
            z = logits(p, x16, pv)
            ce = (
                jax.nn.logsumexp(z, -1)
                - jnp.take_along_axis(z, jnp.maximum(y, 0)[..., None], -1)[..., 0]
            )
            mask = (y >= 0).astype(jnp.float32)
            return (ce * mask).sum() / mask.sum()

        loss, grads = jax.value_and_grad(loss_fn)(p)
        updates, opt_state = opt.update(grads, opt_state, p)
        return optax.apply_updates(p, updates), opt_state, loss

    rng = np.random.default_rng(0)
    for s in range(steps):
        if s % per_epoch == 0:
            order = rng.permutation(train_rows)
        at = (s % per_epoch) * rows_per_step
        rows = np.sort(order[at : at + rows_per_step])
        params, opt_state, loss = step(
            params, opt_state, states[rows], prev[rows], label[rows]
        )
        if s % 500 == 0 or s == steps - 1:
            print(f"step {s}/{steps} loss {float(loss):.4f}", flush=True)
    print(f"held out, accepted drafts a step: trained {accepted(params):.3f}")
    safetensors.flax.save_file(
        {
            f"{PREFIX}{n}.weight": params[k].astype(jnp.bfloat16)
            for k, n in NAMES.items()
        },
        args.out,
    )


if __name__ == "__main__":
    main()
