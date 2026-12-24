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
"""How often an Engram n-gram (2- and 3-grams of token ids) repeats within a 1,024-token prefill chunk and
across one request's decode steps: the reads a row cache or a within-chunk dedupe could save."""
import json, sys
from transformers import AutoTokenizer

tok = AutoTokenizer.from_pretrained("tencent/Hy4-flash-FP8")
texts = []
for path in sys.argv[1:]:
    for line in open(path):
        r = json.loads(line)
        texts.append(r["response"])
ids = [tok.encode(t) for t in texts[:400]]
for n in (2, 3):
    tot = rep = 0
    dec_tot = dec_rep = 0
    for seq in ids:
        grams = [tuple(seq[i - n + 1:i + 1]) for i in range(n - 1, len(seq))]
        for s in range(0, len(grams), 1024):
            chunk = grams[s:s + 1024]
            tot += len(chunk)
            rep += len(chunk) - len(set(chunk))
        seen = set()
        for g in grams:  # decode: one new n-gram a step, cache of everything the request read
            dec_tot += 1
            dec_rep += g in seen
            seen.add(g)
    print(f"{n}-grams: within 1,024-token chunks {100 * rep / tot:.1f}% repeat; "
          f"over a request's decode {100 * dec_rep / dec_tot:.1f}% were read before ({tot} n-grams, {len(ids)} responses)")
