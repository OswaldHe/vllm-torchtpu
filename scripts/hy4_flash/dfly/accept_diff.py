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
"""Acceptance between two accept.sh lines: python accept_diff.py "BEFORE" "AFTER"."""
import sys
a, b = ([float(x) for x in s.split()] for s in sys.argv[1:3])
d = [y - x for x, y in zip(a, b)]
drafts, tokens, accepted, per_pos = d[0], d[1], d[2], d[3:]
print(f"drafts {drafts:.0f}  mean acceptance length {1 + accepted / drafts:.3f}  "
      f"draft acceptance {accepted / tokens:.1%}  per position "
      + " ".join(f"{p / drafts:.0%}" for p in per_pos))
