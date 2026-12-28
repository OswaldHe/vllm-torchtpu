# Hy4-Flash measurement scripts

These scripts produced the accuracy and speed results in
`src/vllm_torchtpu/models/hy_v4_flash/README.md`. They run on a TPU v6e-8 VM
against a server on `http://localhost:8000`. Each script is kept as it ran,
with four changes. Paths come from `kit_env.sh` or the script's own folder.
Scratch outputs go to `/tmp/hy4_flash`. Lines that paused an unrelated
background job are gone. The license header is new.

## Setup

1. Build the repo's virtual environment (`.venv` at the repo root) as the
   developer guide describes, and download `tencent/Hy4-flash-FP8`.
2. Run `./prepare_data.sh`. It downloads the datasets at the revisions the
   measurements used, checks the Spec-Bench and sonnet text files against
   their SHA-256 hashes and cuts the sonnet slices. It then builds the prompt
   sets in `dfx/tasks*/`, downloads SemiAnalysis's Claude Code traces and
   builds the agentic replay's token pool in `data/agentx/` (both checked
   against SHA-256 hashes), and fetches the retrained drafter correction to
   `dfx/corr/serve7.safetensors`. The correction is in the private
   Hugging Face repo `OswaldHe123/hy4-flash-drafter`, so this last step
   needs `HF_TOKEN` with read access to it. A run of the script on
   2026-12-24 reproduced every data file, prompt set and weight file the
   measurements read, byte for byte.

`kit_env.sh` sets `HY4_KIT` (this folder), `VLLM_REPO` (the checkout to
serve, two levels up) and `VLLM_VENV` (its `.venv`). Set any of them to
override it. Data, prompt sets and results go under `HY4_KIT`, in the
folders that `.gitignore` lists.

`plot_pareto.py` needs matplotlib, which the repo's environment doesn't
have. The plots in the model README came from a separate one:
`python3 -m venv .plotvenv && .plotvenv/bin/pip install matplotlib==3.10.9`.

## Serving

- `serve_hy4.sh LOG [vllm args]` starts `vllm serve` with TP8 + EP, an FP8
  KV cache and the environment the model needs.
- `HY4_MODE` switches `serve_hy4.sh`, and every script that serves through
  it, to the settings of the best measured result for a workload.
  `HY4_MODE=chat` is standard chat: the final configuration of the
  concurrency sweep (the Pareto frontier) and of the chat revenue.
  `HY4_MODE=agent` is multi-turn agent sessions: prefix caching, a
  131,072-token context, 2,048-token steps, 0.96 of the HBM and a 400 GB KV
  store in host memory (`HY4_HOST_STORE_BYTES`). `K` sets the draft tokens
  per step (default 7; 5 earns the most on chat prompts at concurrency 128
  and above). `HY4_PRINT_CMD=1` prints a mode's environment and its `vllm
  serve` command and starts nothing.

  | Result | Command |
  | :--- | :--- |
  | Pareto frontier, 1k / 1k | `HY4_MODE=chat CONCS="1 2 4 8 16 32 64 96 128 192 256" dfx/sonnet_points.sh TAG` |
  | Best chat revenue (Spec-Bench prompts, 5 draft tokens) | `HY4_MODE=chat K=5 CONCS= SPEC_CONCS="128 192" SPEC_PROMPTS=1440 dfx/sonnet_points.sh TAG`, then `python3 cost_model.py bench_hy4/sweep_TAG specbench` |
  | Best agent revenue (64 warm-started sessions, 750 s) | `HY4_MODE=agent dfx/offload_drive.sh TAG`, then `python3 report/collect.py KIT EVALS report/measured.json agent_sessions` for the 300 s to 700 s window (it reads the runs named FPQ96a and FPQ96b) |
- `dfly/serve_env.sh RUN_DIR [args]` adds the expert placement in
  `runs/kCO/placement.json`, tcmalloc and the phased profiler. kCO spreads
  experts that the same small steps touch across chips. In `runs/kCO/`,
  `record_routes.patch` records each step's experts, `step_load.py` sends the
  calibration load and `place.py` fits it. `TPU_EXPERT_PLACEMENT=runs/k59/placement.json` (made by
  `runs/k59/cal/`) serves the earlier placement.
- `sc2/serve.sh RUN_DIR [args]` adds a 34,816-token context, and
  `dfx/session.sh` serves through it. With `SRC=DIR`, it serves the source
  tree in `DIR` ahead of the editable install.

## Scripts behind the README

| README section | Scripts |
| :--- | :--- |
| Performance (random data) | `bench_hy4.sh`, `full_table.sh`, `table_md.py`, `summ.py`; `runs/*/benches.sh` and `runs/*/capture.sh` for each optimization iteration |
| Accuracy, smoke test | `smoke_test.py`, `evals.py` (MMLU-Pro, ARC-Challenge, U-MATH), `umath_rejudge.py`, `run_evals.sh` |
| DFly performance and the SparseCore co-design | `dfly/bench_specbench.sh`, `dfly/accept.sh`, `sc2/bench.sh`, `sc2/bench_t.sh`, `sc2/suite.sh`, `sc2/ablate.sh`, `sc2/chain.sh`, `sc2/steptime.py`, `runs/kDF*/` |
| Longer windows and draft skipping | `dfx/run_k7.sh`, `dfx/run_he.sh`, `dfx/run_fresh.sh`, `dfx/run_sb.sh`, `dfx/run_tb.sh`, `dfx/rebase_drive.sh`, `dfx/jac_drive.sh`, `dfx/phj_drive.sh` |
| Before and after on standard tasks | `dfx/qk_drive.sh` (the start), `dfx/qb_drive.sh` (second path off), `dfx/qf2_drive.sh` (final configuration), each running `dfx/qb_cmds.sh`; `dfx/pairscore.py`, `dfx/degen_ids.py`, `dfx/sweep_table.py` |
| Speeds of the recommended configuration | `bench_sweep.sh`, `dfx/sweep_drive.sh`; the concurrency sweep to 128: `dfx/pareto_drive.sh`, `dfx/pareto_cmds.sh`, `sweep_tables.py`, `plot_pareto.py`; the 2,048-token step test: `dfx/sonnet_points.sh` |
| Sequence-parallel streams (Serving), change 4's gathered steps and `TPU_GREEDY_TOP_TOKENS` | `dfx/sonnet_points.sh`: `CHECK=1` saves concurrency-1 outputs for `dfx/same_outputs.py`, `AFTER` runs `evals.py` against the server, `SPEC_CONCS` adds Spec-Bench and `PROFILE_CONC` profiles; `cost_model.py` |
| Retrained hidden correction | `dfx/make_train.py`, `dfx/tdump_drive.sh`, `dfx/tdump2_drive.sh`, `dfx/tdump3_drive.sh` (slot-state dumps), `dfx/train_corr.py` (`scripts/hy4_flash_train_dfly_correction.py` is its cleaned-up copy), `dfx/corr_drive.sh`, `dfx/after_corr.sh` |
| Second path at concurrency 1 | `dfx/tree_drive.sh`, `dfx/tfix_drive.sh`, `dfx/tfix2_drive.sh`, `dfx/tmerge_drive.sh`, `dfx/tone_drive.sh`, `dfx/tgate_drive.sh`, `dfx/tcost_drive.sh`, `dfx/tcut_drive.sh`, `dfx/tpad_drive.sh`, `dfx/tprof_drive.sh`, `dfx/tprof2_drive.sh`, `dfx/hot_drive.sh`, `dfx/qf_drive.sh`, `dfx/qr_drive.sh`, `dfx/qx_drive.sh`, `dfx/qy_drive.sh`, `dfx/qz_drive.sh`, `dfx/pc8_drive.sh`, `dfx/sim_tree.py`, `dfx/sim_tree2.py`, `dfx/route_sim.py` |
| Methods measured and not used | `dfx/train_ttt.py`, `dfx/sim_ttt.py`, `dfx/sim_knn.py`, `dfx/sim_corpus*.py`, `dfx/plugins.sh`, `dfx/k3_drive.sh`, `dfx/tdump13_drive.sh`, `dfx/after13.sh`, `dfx/t13_drive.sh`, `dfx/tb_drive.sh`, `dfx/qt_drive.sh` |
| `serving_cost_2026-12-24.md` (throughput up to 256 requests and the cost of serving) | `dfx/pareto_drive.sh`, `dfx/sonnet_points.sh`, `dfx/conc_drive.sh`, `dfx/conc_cmds.sh`, `cost_model.py` |
| Prefix caching on Claude Code sessions | `dfx/agentic_drive.sh`, `dfx/agentic_cmds.sh`, `dfx/agentic_replay.py` (the replay client and the output comparison), `dfx/agentic_pool.py` (its token pool), `dfx/offload_drive.sh` (host offload), `agentic_tables.py`, `plot_pareto.py` |
| Long-context decode at low concurrency | `dfx/probe_drive.sh`, `dfx/probe_cmds.sh`, `dfx/probe_table.py`, `dfx/batchvar_drive.sh` |
| `docs/reports/hy4_flash_tpu_v6e.md` (the report on the whole port) | `report/collect.py` (sweeps and profiles into `report/measured.json`), `report/curated.json` (numbers copied from the model README and the SparseCore experiment reports), `report/figures.py` and `report/animations.py` (the charts and GIFs, with the plot environment above), `report/check_text.py` (fails on a date, a clock time or a commit hash before the appendix, and on a missing image) |

`dfx/client.py` is the streaming client of the standard-task runs. It
computes TTFT and TPOT the way `vllm bench serve` does, keeps each
request's token IDs and reads the server's speculative-decoding counters.
`dfx/session.sh NAME "ENV=..." CMDFILE` serves one configuration, runs the
command file against it and stops the server. Each `dfx/*_drive.sh` runs
one experiment as a list of sessions, and its first comment says what it
measured.

## Rerunning an experiment

Most drive scripts set `SRC` to a snapshot of `src/` in `dfx/snap/`, which
isn't in the repo. To rerun one, check out the commit that its comment or
the model README names, and remove the `SRC` line. The microbenchmarks in
`runs/k61/microbench/` and `runs/kSC_select/` compare a kernel with its
previous version. They import that version as `mla_old` or `indexpool_old`
from a `kvw/` folder next to them: write it there from the commit before the
change under test with `git show`. Profile analysis scripts read the
`prof/` folders that the capture scripts write.
