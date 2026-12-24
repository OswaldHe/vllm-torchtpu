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
import os
KIT = os.environ.get("HY4_KIT") or os.path.abspath(
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../..")
)
import sys, glob, numpy as np
sys.path.insert(0, __import__('os').path.dirname(__import__('os').path.abspath(__file__)))
import timeline
for run in sys.argv[2:]:
    d = sorted(glob.glob(f"{KIT}/runs/{run}/prof/{sys.argv[1]}/plugins/profile/*"))[-1]
    ev = timeline.events(d)
    for dev in ("/device:TPU:0",):
        xs = np.array([e[4] for e in ev if e[0] == dev and e[1] == "XLA Ops" and e[2].startswith("dense_expert_moe")])
        print(f"{run} {dev}: n={len(xs)} mean {xs.mean():.1f} p10 {np.percentile(xs,10):.1f} p50 {np.median(xs):.1f} p90 {np.percentile(xs,90):.1f} us")
