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
"""Co-activation expert placement for Hy4-Flash (TPU_EXPERT_PLACEMENT), from
recorded steps.

At small batches a MoE layer reads the weights of every expert a step touches,
about 4.4 us each, and the layer waits for the chip that touches the most. Placing
experts that fire in the same steps on different chips lowers that maximum.

Inputs: fit.npz and held.npz from `record_routes.patch` (`hy4_dump_routes`, rank 0)
after `step_load.py`: per MoE layer, the experts each step touched (slot ids of
CURRENT.json's placement) and its live tokens. Steps of 1 to 64 live tokens count. Per
layer, random pair swaps that don't raise the cost minimize the sum over fit steps of
the busiest chip's touched experts, plus a term that keeps each chip's summed touch
frequency level. Prints the busiest chip's mean touched experts on the held-out steps
for CURRENT.json, the new placement and a random one. `--all` fits on both sets (its
held-out figures are then in-sample).

Usage: place.py ROUTES_DIR CURRENT.json OUT.json [SWAPS] [--all]
"""

import json
import multiprocessing as mp
import re
import sys

import numpy as np

args = [a for a in sys.argv[1:] if a != "--all"]
FIT_ALL = "--all" in sys.argv[1:]
rdir, cur_path, out_path = args[:3]
SWAPS = int(args[3]) if len(args) > 3 else 30000
CHIPS, PER, EXPERTS = 8, 64, 512


def steps(npz, name, lo, hi):
    rec, cnt = npz[name + "._route_rec"], npz[name + "._route_cnt"]
    idx = np.arange(lo, hi) % rec.shape[0]
    live = cnt[idx, 0]
    keep = (live >= 1) & (live <= 64)
    return np.asfortranarray(rec[idx][keep].astype(np.float32))


def layer_of(name):
    return int(re.search(r"layers\.(\d+)\.", name).group(1))


def busiest(x, chip_of):
    loads = np.stack([x[:, chip_of == c].sum(1) for c in range(CHIPS)], 1)
    return loads.max(1).mean(), loads.mean(1).mean()


def fit_layer(name):
    rng = np.random.default_rng(layer_of(name))
    fit, held = np.load(f"{rdir}/fit.npz"), np.load(f"{rdir}/held.npz")
    p_fit = int(fit[name + "._route_ptr"][0])
    p_held = int(held[name + "._route_ptr"][0])
    xf = steps(fit, name, 0, p_fit)
    xh = steps(held, name, p_fit, p_held)
    if FIT_ALL:
        xf = np.asfortranarray(np.concatenate([xf, xh]))
    chip = np.arange(EXPERTS) // PER
    freq = xf.mean(0)
    target = freq.sum() / CHIPS
    lam = 2.0 * xf.shape[0] / target
    loads = np.stack([xf[:, chip == c].sum(1) for c in range(CHIPS)], 1)
    pop = np.array([freq[chip == c].sum() for c in range(CHIPS)])

    def cost():
        return loads.max(1).sum() + lam * np.abs(pop - target).sum() / CHIPS

    best = cost()
    for _ in range(SWAPS):
        s1, s2 = rng.integers(0, EXPERTS, 2)
        c1, c2 = chip[s1], chip[s2]
        if c1 == c2:
            continue
        d, dp = xf[:, s2] - xf[:, s1], freq[s2] - freq[s1]
        loads[:, c1] += d
        loads[:, c2] -= d
        pop[c1] += dp
        pop[c2] -= dp
        new = cost()
        if new <= best:
            best = new
            chip[s1], chip[s2] = c2, c1
        else:
            loads[:, c1] -= d
            loads[:, c2] += d
            pop[c1] -= dp
            pop[c2] += dp
    base = np.arange(EXPERTS) // PER
    stats = {
        "current": busiest(xh, base),
        "new": busiest(xh, chip),
        "random": busiest(xh, rng.permutation(EXPERTS) // PER),
    }
    return name, chip, stats, len(xf), len(xh)


def main():
    with open(cur_path) as f:
        cur = json.load(f)
    names = sorted(
        {k.rsplit("._route", 1)[0] for k in np.load(f"{rdir}/fit.npz").files}
    )
    with mp.Pool(len(names)) as pool:
        results = pool.map(fit_layer, names)
    out = {"experts": cur["experts"], "shards": cur["shards"], "layers": {}}
    totals = {"current": [], "new": [], "random": []}
    for name, chip, stats, n_fit, n_held in results:
        layer = str(layer_of(name))
        slot_expert = np.array(cur["layers"][layer]).reshape(-1)
        out["layers"][layer] = [
            [int(e) for e in slot_expert[chip == c]] for c in range(CHIPS)
        ]
        flat = sorted(e for r in out["layers"][layer] for e in r)
        assert flat == list(range(EXPERTS)), layer
        for k, v in stats.items():
            totals[k].append(v)
        ratios = " ".join(f"{k} {v[0] / v[1]:.3f}" for k, v in stats.items())
        print(
            f"layer {layer}: {n_fit} fit, {n_held} "
            f"held-out steps; busiest/mean {ratios}"
        )
    for k, v in totals.items():
        a = np.array(v)
        print(
            f"{k}: busiest chip {a[:, 0].mean():.2f} touched "
            f"experts, mean chip {a[:, 1].mean():.2f}"
        )
    with open(out_path, "w") as f:
        json.dump(out, f)
    print("wrote", out_path)


if __name__ == "__main__":
    main()
