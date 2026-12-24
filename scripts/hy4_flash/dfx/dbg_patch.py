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
"""Debug-only edits to a snapshot's tree.py (never the repo): with the file
FORCE_WIN present, the second path equals the first and always wins, and the
first 12 steps log which caches differ between the scratch and main pages."""
import os
KIT = os.environ.get("HY4_KIT") or os.path.abspath(
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
)
import sys
p = sys.argv[1] + "/vllm_torchtpu/models/hy_v4_flash/tree.py"
s = open(p).read()
def rep(old, new):
    global s
    assert s.count(old) == 1, (s.count(old), old[:70])
    s = s.replace(old, new)
FLAG = f"{KIT}/dfx/snap/FORCE_WIN"
rep("    win = accepted[1] > accepted[0]\n",
    "    win = (accepted[1] > accepted[0]) | (plan[3] == 2)\n")
rep('''        state = getattr(runner, "_token_padding_state", None)
        mask = None if state is None else state.local_padding_mask
''', f'''        import os
        force_win = os.path.exists("{FLAG}")
        if force_win:
            path = (path[0], input_ids[1 : self.q].view(1, -1).to(path[1].dtype).clone())
        dbg = force_win and getattr(self, "_neq", 0) < 12
        if dbg:
            self._neq = getattr(self, "_neq", 0) + 1
            caches = self._backbone.paged_caches()
            plan_now = self._plan.tolist()
            before = [i for i, c in enumerate(caches) if plan_now[1] and not torch.equal(c[0], c[plan_now[1]])]
        state = getattr(runner, "_token_padding_state", None)
        mask = None if state is None else state.local_padding_mask
''')
rep('''        hidden = self._finish(''', '''        if dbg:
            page = int(main[0])
            after = [i for i, c in enumerate(caches) if not torch.equal(c[0], c[page])]
            shapes = sorted({(tuple(caches[i].shape[1:]), str(caches[i].dtype)) for i in after})
            rope = caches[1]
            rows = (rope[0] != rope[page]).flatten(1).any(1).nonzero().flatten().tolist()
            p0 = int(positions[0]); q = self.q
            toks = []
            for pos in range(p0 - 4, p0 + q + 4):
                o = pos % 1024
                n_eq = all(bool(torch.equal(c[0, o], c[page, o])) for c in caches[0::2][:5] if c.dim() == 4 and c.shape[1] == 1024)
                r_eq = bool(torch.equal(rope[0, o // 4, o % 4], rope[page, o // 4, o % 4]))
                toks.append(f"{pos - p0}:{'n' if not n_eq else ''}{'r' if not r_eq else ''}")
            hd = (hidden[:q].float() - hidden[q:2 * q].float()).abs().max().item()
            logger.warning("TREE_TOK p0 %d hd %.3g sl %d %s", p0, hd, int(seq_lens[0]), " ".join(toks))
            logger.warning("TREE_NEQ p0 %d page %d plan %s before %s after %s shapes %s rope_rows %s",
                           int(positions[0]), page, plan_now, before, after, shapes, rows[:40])
        if force_win:
            self._plan[3:4].fill_(2)
        hidden = self._finish(''')
rep('''        self._plan = backbone.tree_pages
''', '''        self._plan = backbone.tree_pages
        self._backbone = backbone
''')
rep("""            hidden, input_ids, mask, main, list(self._proposer._snapshots), self._plan
        )
""", """            hidden, input_ids, mask, main, list(self._proposer._snapshots), self._plan
        )
        if os.path.exists(f"{KIT}/dfx/snap/NOBACK"):
            self._plan.zero_()
""")
open(p, "w").write(s)
print("patched", p)
