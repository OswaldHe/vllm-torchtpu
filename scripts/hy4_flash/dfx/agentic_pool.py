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
"""Token pool for the agentic replay (agentic_replay.py): the Python source of
an installed vLLM, files in path order, each after a `# file: PATH` line,
tokenized with the model's tokenizer.json and saved as little-endian uint32.

Usage: python agentic_pool.py VLLM_PACKAGE_DIR TOKENIZER_JSON OUT.u32
Needs the `tokenizers` package (no torch).
"""

import array
import hashlib
import os
import sys

from tokenizers import Tokenizer

root, tok_path, out = sys.argv[1:4]
tok = Tokenizer.from_file(tok_path)
paths = sorted(
    os.path.join(d, f) for d, _, fs in os.walk(root) for f in fs if f.endswith(".py")
)
ids = array.array("I")
for p in paths:
    with open(p, encoding="utf-8", errors="replace") as src:
        text = f"# file: {os.path.relpath(p, root)}\n" + src.read()
    ids.extend(tok.encode(text, add_special_tokens=False).ids)
if sys.byteorder != "little":
    ids.byteswap()
data = ids.tobytes()
with open(out, "wb") as dst:
    dst.write(data)
print(
    f"{len(paths)} files, {len(ids):,} tokens, max id "
    f"{max(ids)}, sha256 {hashlib.sha256(data).hexdigest()}"
)
