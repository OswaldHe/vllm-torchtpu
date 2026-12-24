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
"""Load one rank's XPlane as Chrome trace events (cached as JSON)."""
import json, os, sys, hashlib
def load(path):
    cache = f"{__import__('os').path.dirname(__import__('os').path.abspath(__file__))}/trace_cache/{hashlib.md5(path.encode()).hexdigest()}.json"
    if os.path.exists(cache):
        return json.load(open(cache))
    from xprof.convert import raw_to_tool_data
    data, _ = raw_to_tool_data.xspace_to_tool_data([path], "trace_viewer", {})
    d = json.loads(data.decode() if isinstance(data, bytes) else data)
    os.makedirs(os.path.dirname(cache), exist_ok=True)
    json.dump(d, open(cache, "w"))
    return d
