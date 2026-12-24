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
"""At each first divergence between a reference run and another, the
reference server's log-probabilities of both runs' next tokens.

Usage: divergence.py REF.jsonl OTHER.jsonl...   (a server on :8000, from dfx/)
For each request whose outputs differ, the prompt plus the common output
prefix goes to /v1/completions (1 token, top 20 log-probabilities as token
ids); prints the gap logprob(ref token) - logprob(other token). A gap near 0
is a near-tie that numerics can flip; a large gap would be a wrong token.
"""
import json
import sys
import urllib.request

import numpy as np

URL = "http://localhost:8000/v1/completions"
MODEL = json.loads(urllib.request.urlopen("http://localhost:8000/v1/models").read())["data"][0]["id"]


def load(path):
    out = {}
    for line in open(path):
        r = json.loads(line)
        out[r["id"]] = (r["prompt_ids"], [t for _, ids in r["chunks"] for t in ids])
    return out


def top(prefix):
    body = {"model": MODEL, "prompt": prefix, "max_tokens": 1, "temperature": 0,
            "logprobs": 20, "return_tokens_as_token_ids": True}
    req = urllib.request.Request(URL, json.dumps(body).encode(), {"Content-Type": "application/json"})
    r = json.loads(urllib.request.urlopen(req, timeout=120).read())
    lp = r["choices"][0]["logprobs"]["top_logprobs"][0]
    return {int(k.split(":")[1]): v for k, v in lp.items()}


ref = load(sys.argv[1])
for path in sys.argv[2:]:
    other = load(path)
    gaps, missing = [], 0
    for rid, (prompt, a) in ref.items():
        if rid not in other:
            continue
        b = other[rid][1]
        d = next((i for i in range(min(len(a), len(b))) if a[i] != b[i]), None)
        if d is None:
            continue
        lp = top(prompt + a[:d])
        if a[d] in lp and b[d] in lp:
            gaps.append(lp[a[d]] - lp[b[d]])
        else:
            missing += 1
    g = np.array(gaps)
    print(f"{path}: {len(gaps) + missing} divergences; gap (nats) median {np.median(g):.4f}, "
          f"90% {np.quantile(g, 0.9):.4f}, max {g.max():.4f}; other token not in top 20: {missing}; "
          f"gaps < 0 (reference server prefers the other token): {(g < 0).sum()}")
