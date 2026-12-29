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
"""Checks the text of docs/reports/hy4_flash_tpu_v6e.md before a hand-over.

The body of the report (everything before the "## Appendix" heading) names a
build by what it changed. It holds no calendar date, no clock time and no
commit hash; the appendices and the figures may hold them. The check also
fails when an image link of the report points at a missing file.

Usage: python3 check_text.py [REPORT.md]
Prints each finding as FILE:LINE and exits 1 when there is one.
"""

import pathlib
import re
import sys

DEFAULT = (
    pathlib.Path(__file__).resolve().parents[3] / "docs/reports/hy4_flash_tpu_v6e.md"
)
MONTHS = "Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec"
BODY_RULES = {
    "calendar date": re.compile(
        rf"\b(?:{MONTHS})[a-z]* \d{{1,2}}\b|\b20\d\d-\d\d-\d\d\b"
    ),
    "clock time": re.compile(r"\b\d{1,2}:\d\d(?::\d\d)?(?: ?UTC)?\b"),
    "commit hash": re.compile(r"`[0-9a-f]{7,40}`"),
}
IMAGE = re.compile(r"!\[[^\]]*\]\(([^)\s]+)\)")


def main() -> int:
    path = pathlib.Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT
    findings = []
    in_body = True
    for number, line in enumerate(path.read_text().splitlines(), 1):
        if line.startswith("## Appendix"):
            in_body = False
        for target in IMAGE.findall(line):
            if "://" not in target and not (path.parent / target).is_file():
                findings.append((number, "missing image", target))
        if not in_body:
            continue
        for name, rule in BODY_RULES.items():
            for hit in rule.findall(line):
                findings.append((number, name, hit))
    for number, name, hit in findings:
        print(f"{path}:{number}: {name}: {hit}")
    print(f"{len(findings)} finding(s) in {path.name}")
    return 1 if findings else 0


if __name__ == "__main__":
    sys.exit(main())
