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
"""Trains the DFly drafter's hidden correction on its own slot states, with the
target's tokens as labels; the drafter layers, the embedding and the LM head
stay frozen. Runs on one TPU chip.

Usage (from the kit directory, nothing else on the chips):
  TPU_VISIBLE_CHIPS=0 TPU_PROCESS_BOUNDS=1,1,1 TPU_CHIPS_PER_PROCESS_BOUNDS=1,1,1 \
  python -I dfx/train_corr.py RUN_DIR [--epochs 2] [--lr 3e-5] [--batch 4096]
      [--save OUT.npz] [--load IN.npz] [--final]
RUN_DIR: a src_tdump run (dump.idx, dump.bin, bounds.txt). dump.idx has one
line per drafted row: "req_id anchor bonus d1,...,dK" (the routed drafts);
dump.bin holds each row's K slot states (bf16, [K, 3072]).

Labels: each request's tokens rebuilt from its steps (the bonus at each
anchor, then the drafts the next anchor shows were accepted). A slot's input
is the token before it (teacher forcing): while a request's drafts are all
right, that is what the drafter reads, so a step's accepted drafts are its
leading correct slots. Validation: the training prompts' requests whose id
hashes to 0 mod 10. --final also scores the held-out segment (bounds.txt),
once, after the choices are made on validation.
"""

import argparse
import json
import os
import time
import zlib

import jax
import jax.numpy as jnp
import numpy as np
import optax
import safetensors.flax
from safetensors import safe_open

CKPT = os.path.expanduser("~/.cache/huggingface/hub/models--tencent--Hy4-flash-FP8/snapshots/"
                          "8ae0de2741c06143d5f6132f980c52cc46abf287/")
PREFIX = "model.dfly_layers.hidden_correction."
MASK = 120009
H = 3072
EPS = 1e-5


def tensor(name):
    index = json.load(open(CKPT + "model.safetensors.index.json"))["weight_map"]
    with safe_open(CKPT + index[name], "flax") as f:
        return f.get_tensor(name)


def segments(run):
    """[(name, lo, hi, taskdir, tasks)] from bounds.txt: "start N", then one
    line per client run, "NAME END [TASKDIR TASK,TASK...]" (without the task
    list: TASKS[NAME], or tasks.txt's for the training segment)."""
    lines = [l.split() for l in open(os.path.join(run, "bounds.txt"))]
    tf = os.path.join(run, "tasks.txt")
    extra = open(tf).read().split() if os.path.exists(tf) else None
    out, lo = [], int(lines[0][1])
    for name, end, *spec in lines[1:]:
        if spec:
            taskdir, names = spec[0], tuple(spec[1].split(","))
        elif name == "train" and extra:
            taskdir, names = extra[0], tuple(extra[1:])
        else:
            taskdir, names = TASKS[name]
        out.append((name, lo, int(end), taskdir, names))
        lo = int(end)
    return out


def parse(run, K):
    """Per row: request, anchor, bonus, drafts."""
    reqs, anchors, bonus, drafts = [], [], [], []
    for line in open(os.path.join(run, "dump.idx")):
        r, a, b, d = line.split()
        reqs.append(r)
        anchors.append(int(a))
        bonus.append(int(b))
        drafts.append([int(x) for x in d.split(",")])
    drafts = np.array(drafts, dtype=np.int32)
    assert drafts.shape[1] == K, drafts.shape
    return reqs, np.array(anchors), np.array(bonus), drafts


def labels(reqs, anchors, bonus, drafts, lo, hi, K):
    """prev, label: [R, K] int32 (-1 unknown) for rows lo..hi; stats."""
    R = len(reqs)
    prev = np.full((R, K), -1, np.int32)
    lab = np.full((R, K), -1, np.int32)
    by = {}
    for i in range(lo, hi):
        by.setdefault(reqs[i], []).append(i)
    bad = mism = checked = 0
    for r, rows in by.items():
        a = anchors[rows]
        if np.any(np.diff(a) <= 0) or np.any(np.diff(a) - 1 > K):
            bad += 1
            continue
        tok = {}
        for s, i in enumerate(rows):
            tok[a[s]] = bonus[i]
            if s + 1 < len(rows):
                acc = a[s + 1] - a[s] - 1
                for j in range(1, acc + 1):
                    tok[a[s] + j] = drafts[i, j - 1]
                if acc < K and drafts[i, acc] != MASK:
                    checked += 1
                    mism += drafts[i, acc] == bonus[rows[s + 1]]
        last = a[-1]
        for s, i in enumerate(rows):
            for j in range(1, K + 1):
                if a[s] + j <= last:
                    prev[i, j - 1] = tok[a[s] + j - 1]
                    lab[i, j - 1] = tok[a[s] + j]
    return prev, lab, dict(requests=len(by), bad=bad, rejected_checked=checked,
                           rejected_equal_next=int(mism))


def rms(x, w):
    x = x.astype(jnp.float32)
    x = x * jax.lax.rsqrt(jnp.mean(x * x, -1, keepdims=True) + EPS)
    return x.astype(jnp.bfloat16) * w


def correct(p, h, e, r):
    """h + down(silu(gate(c)) * up(c)), c = [norm(h), norm(e)] (bf16 like the
    server; f32 out). With the recurrent weights (gate_r, up_r, rn), c also
    holds norm(r), the previous slot's corrected state (zeros at slot 1)."""
    bf = jnp.bfloat16
    c = jnp.concatenate([rms(h, p["hn"].astype(bf)), rms(e, p["en"].astype(bf))], -1)
    dot = lambda x, w: jnp.dot(x, w.astype(bf).T, preferred_element_type=jnp.float32)
    g, u = dot(c, p["gate"]), dot(c, p["up"])
    if "gate_r" in p:
        cr = rms(r, p["rn"].astype(bf))
        g, u = g + dot(cr, p["gate_r"]), u + dot(cr, p["up_r"])
    a = (jax.nn.silu(g) * u).astype(bf)
    return h.astype(jnp.float32) + dot(a, p["down"]).astype(bf).astype(jnp.float32)


TASKS = {"train": ("tasks_train", ("code", "codenr", "json", "write", "math")),
         "holdout": ("tasks_holdout", ("code", "codex", "json", "jsonx", "write"))}


def tasks_of(reqs, lo, hi, spec):
    """Each row's task: requests in order of first appearance, against the
    client's task order and sizes (`--n` caps: 10000 train, 100 holdout)."""
    d, names = spec
    here = os.path.dirname(os.path.abspath(__file__))
    cap = 100 if d == "tasks_holdout" else 10000
    sizes = [min(cap, sum(1 for _ in open(f"{here}/{d}/{n}.jsonl"))) for n in names]
    edges = np.cumsum(sizes)
    first = {}
    for i in range(lo, hi):
        first.setdefault(reqs[i], len(first))
    return [names[min(int(np.searchsorted(edges, first[reqs[i]], side="right")), len(names) - 1)]
            for i in range(lo, hi)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run", nargs="+")
    ap.add_argument("--k", type=int, default=7)
    ap.add_argument("--epochs", type=float, default=2)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--batch", type=int, default=4096, help="slots per step")
    ap.add_argument("--arch", choices=("base", "rec"), default="base")
    ap.add_argument("--slot-decay", type=float, default=1.0,
                    help="weight slot j's loss by DECAY**(j-1)")
    ap.add_argument("--train-frac", type=float, default=1.0,
                    help="train on this fraction of the training requests")
    ap.add_argument("--only-task", help="train and validate on this task's requests only")
    ap.add_argument("--save")
    ap.add_argument("--load")
    ap.add_argument("--final", action="store_true")
    args = ap.parse_args()
    K = args.k
    t0 = time.time()
    reqs, anchors, bonus, drafts, hids, prev, lab, task, segs = [], [], [], [], [], [], [], [], []
    for run in args.run:
        r_, a_, b_, d_ = parse(run, K)
        n = len(r_)
        h_ = np.fromfile(os.path.join(run, "dump.bin"), dtype=np.int16)
        assert h_.size == n * K * H, (run, h_.size, n)
        base_row = len(reqs)
        pv = np.full((n, K), -1, np.int32)
        lb = np.full((n, K), -1, np.int32)
        tk = np.array([""] * n, dtype=object)
        cache = os.path.join(run, f"labels_k{K}.npz")
        fresh = os.path.exists(cache) and os.path.getmtime(cache) > os.path.getmtime(
            os.path.join(run, "bounds.txt"))
        if fresh:
            z = np.load(cache, allow_pickle=True)
            pv, lb, tk = z["prev"], z["lab"], z["task"]
        for name, lo, hi, taskdir, names in segments(run):
            if not fresh:
                p_, l_, st = labels(r_, a_, b_, d_, lo, hi, K)
                pv[lo:hi], lb[lo:hi] = p_[lo:hi], l_[lo:hi]
                tk[lo:hi] = tasks_of(r_, lo, hi, (taskdir, names))
                print(run, name, taskdir, "rows", hi - lo, st, flush=True)
            segs.append((name, base_row + lo, base_row + hi))
        if not fresh:
            np.savez(cache, prev=pv, lab=lb, task=tk)
        reqs += r_
        anchors.append(a_), bonus.append(b_), drafts.append(d_), hids.append(h_.reshape(n, K, H))
        prev.append(pv), lab.append(lb), task.append(tk)
    anchors, bonus, drafts = np.concatenate(anchors), np.concatenate(bonus), np.concatenate(drafts)
    hid = np.concatenate(hids) if len(hids) > 1 else hids[0]
    del hids
    prev, lab, task = np.concatenate(prev), np.concatenate(lab), np.concatenate(task)
    R = len(reqs)
    rows = np.arange(R)
    in_seg = lambda want: np.any([(rows >= lo) & (rows < hi) for n, lo, hi in segs if n == want]
                                 + [np.zeros(R, bool)], 0)
    in_train = in_seg("train")
    is_val = np.array([zlib.crc32(r.encode()) % 10 == 0 for r in reqs])
    some = np.array([zlib.crc32(("frac" + r).encode()) % 1000 < 1000 * args.train_frac
                     for r in reqs])
    if args.only_task:
        some &= task == args.only_task
        is_val &= task == args.only_task
    sets = {"train": in_train & ~is_val & some, "val": in_train & is_val,
            "holdout": in_seg("holdout")}
    print({k: int(v.sum()) for k, v in sets.items()}, f"{time.time() - t0:.0f}s", flush=True)

    dev = jax.devices()[0]
    E = jax.device_put(tensor("model.embed_tokens.weight"), dev)
    LM = jax.device_put(tensor("lm_head.weight"), dev)
    base = {k: tensor(PREFIX + n).astype(jnp.float32) for k, n in
            (("gate", "gate_proj.weight"), ("up", "up_proj.weight"),
             ("down", "down_proj.weight"), ("hn", "hidden_norm.weight"),
             ("en", "embed_norm.weight"))}
    params = dict(base)
    if args.load:
        z = np.load(args.load)
        params = {k: jnp.asarray(z[k]) for k in z.files}
    if args.arch == "rec" and "gate_r" not in params:
        W = base["gate"].shape[0]
        params.update(gate_r=jnp.zeros((W, H), jnp.float32), up_r=jnp.zeros((W, H), jnp.float32),
                      rn=jnp.ones((H,), jnp.float32))

    def chain(p, x16, pv):
        """[B, K, H] f32 corrected states of B rows, slot after slot."""
        h = jax.lax.bitcast_convert_type(x16, jnp.bfloat16)
        r = jnp.zeros(h.shape[::2], jnp.bfloat16)
        out = []
        for k in range(K):
            y = correct(p, h[:, k], E[pv[:, k]], r)
            r = y.astype(jnp.bfloat16)
            out.append(y)
        return jnp.stack(out, 1)

    @jax.jit
    def predict(p, x16, pv):
        y = chain(p, x16, pv).astype(jnp.bfloat16)
        logits = jnp.einsum("bkh,vh->bkv", y, LM, preferred_element_type=jnp.float32)
        return jnp.argmax(logits, -1).astype(jnp.int32)

    def predict_rows(p, ii):
        B = 512
        out = np.zeros((len(ii), K), np.int32)
        for s in range(0, len(ii), B):
            jj = ii[s:s + B]
            n = len(jj)
            jj = np.pad(jj, (0, B - n), mode="edge")
            out[s:s + n] = np.asarray(predict(p, hid[jj], np.maximum(prev[jj], 0)))[:n]
        return out

    def evaluate(p, mask, tag):
        """Teacher-forced accuracy per slot, and the steps' chain acceptance
        over rows whose K labels are all known, overall and per task."""
        idx = np.nonzero(mask & (lab >= 0).all(1))[0]
        right = predict_rows(p, idx) == lab[idx]
        run = np.cumprod(right, 1)
        cond = [right[run[:, j - 1].astype(bool), j].mean() if j else right[:, 0].mean()
                for j in range(K)]
        print(f"{tag}: rows {len(idx)} accepted {run.sum(1).mean():.3f} cum "
              + " ".join(f"{v:.3f}" for v in run.mean(0)) + " | cond "
              + " ".join(f"{v:.3f}" for v in cond), flush=True)
        t = task[idx]
        print("   " + "  ".join(f"{n} {run[t == n].sum(1).mean():.3f}" for n in sorted(set(t))),
              flush=True)
        return run.sum(1).mean()

    # Base check: the recomputed base correction against the server's drafts
    # (int8 head) wherever the drafter read a right prefix.
    chk = np.nonzero(sets["val"] & (lab[:, 0] >= 0))[0][:4000]
    got = predict_rows(base, chk)
    served = drafts[chk]
    read_right = np.zeros_like(got, bool)
    for r, i in enumerate(chk):
        for j in range(K):
            # Slot j read a right prefix iff labels 1..j were the drafts.
            if prev[i, j] >= 0 and served[r, j] != MASK and all(
                    lab[i, q] == served[r, q] for q in range(j)):
                read_right[r, j] = True
    print(f"base vs served drafts: {(got == served)[read_right].mean():.4f} of "
          f"{read_right.sum()}", flush=True)

    evaluate(params, sets["val"], "val (start)")
    if args.epochs > 0:
        train_rows = np.nonzero(sets["train"] & (lab[:, 0] >= 0))[0]
        B = args.batch // K
        per_epoch = len(train_rows) // B
        steps = int(per_epoch * args.epochs)
        sched = optax.warmup_cosine_decay_schedule(0.0, args.lr, min(100, steps // 10), steps)
        opt = optax.chain(optax.clip_by_global_norm(1.0), optax.adamw(sched, weight_decay=0.0))
        state = opt.init(params)

        @jax.jit
        def step(p, st, x16, pv, y):
            def loss_fn(p):
                out = chain(p, x16, jnp.maximum(pv, 0)).astype(jnp.bfloat16)
                logits = jnp.einsum("bkh,vh->bkv", out, LM, preferred_element_type=jnp.float32)
                ce = jax.nn.logsumexp(logits, -1) - jnp.take_along_axis(
                    logits, jnp.maximum(y, 0)[..., None], -1)[..., 0]
                known = (y >= 0).astype(jnp.float32) * args.slot_decay ** jnp.arange(K)
                return (ce * known).sum() / known.sum()
            loss, g = jax.value_and_grad(loss_fn)(p)
            upd, st = opt.update(g, st, p)
            return optax.apply_updates(p, upd), st, loss

        rng = np.random.default_rng(0)
        print(f"train rows {len(train_rows)} rows/step {B} steps {steps}", flush=True)
        t1 = time.time()
        for s in range(steps):
            if s % per_epoch == 0:
                order = rng.permutation(len(train_rows))
            b = np.sort(train_rows[order[(s % per_epoch) * B:(s % per_epoch + 1) * B]])
            params, state, loss = step(params, state, hid[b], prev[b], lab[b])
            if s % 200 == 0 or s == steps - 1:
                print(f"step {s} loss {float(loss):.4f} {time.time() - t1:.0f}s", flush=True)
            if (s + 1) % per_epoch == 0 or s == steps - 1:
                evaluate(params, sets["val"], f"val (step {s + 1})")
    if args.save:
        np.savez(args.save, **{k: np.asarray(v) for k, v in params.items()})
        if "gate_r" not in params:
            # The server's TPU_HY4_DFLY_WEIGHTS file: bf16, checkpoint names.
            names = {"gate": "gate_proj", "up": "up_proj", "down": "down_proj",
                     "hn": "hidden_norm", "en": "embed_norm"}
            safetensors.flax.save_file(
                {f"{PREFIX}{n}.weight": params[k].astype(jnp.bfloat16)
                 for k, n in names.items()},
                args.save.removesuffix(".npz") + ".safetensors")
    if args.final:
        evaluate(base, sets["holdout"], "holdout base")
        evaluate(params, sets["holdout"], "holdout trained")


if __name__ == "__main__":
    main()
