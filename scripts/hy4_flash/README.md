# Hy4-Flash measurement scripts

These scripts reproduce the accuracy, speed and cost results of
[`docs/reports/hy4_flash_tpu_v6e.md`](https://github.com/OswaldHe/vllm-torchtpu/blob/hy4-flash-v6e/docs/reports/hy4_flash_tpu_v6e.md) on the `hy4-flash-v6e` branch. They run on a TPU v6e-8 VM
against a server on `http://localhost:8000`. Paths come from `kit_env.sh` or
the script's own folder.

## Setup

1. Build the repo's virtual environment (`.venv` at the repo root) as the
   developer guide describes, and download `tencent/Hy4-flash-FP8`.
2. Run `./prepare_data.sh`. It downloads the datasets at the revisions the
   measurements used, checks the Spec-Bench and sonnet text files against
   their SHA-256 hashes and cuts the sonnet slices. It then builds the prompt
   sets in `dfx/tasks*/`, downloads SemiAnalysis's Claude Code traces and
   builds the agentic replay's token pool in `data/agentx/` (both checked
   against SHA-256 hashes), and fetches the retrained drafter correction to
   `dfx/corr/serve7.safetensors`. The correction is
   `hidden_correction_k7.safetensors` of
   [OswaldHe123/hy4-flash-drafter](https://huggingface.co/OswaldHe123/hy4-flash-drafter)
   on Hugging Face, and the script checks its SHA-256 hash.

`kit_env.sh` sets `HY4_KIT` (this folder), `VLLM_REPO` (the checkout to
serve, two levels up) and `VLLM_VENV` (its `.venv`). Set any of them to
override it. Data, prompt sets and results go under `HY4_KIT`, in the
folders that `.gitignore` lists.

`plot_pareto.py` and the scripts in `report/` need matplotlib, which the
repo's environment doesn't have. The plots came from a separate one:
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
- A mode passes the model's own settings as the `hy4_flash` section of
  `--additional-config`: its profile (`"chat"` or `"agent"`) and the
  retrained correction (`dfly_weights`). The model README lists the keys.
  `HY4_SETTINGS` is a JSON object merged over that section, for example
  `HY4_SETTINGS='{"debug": {"dfly_tree": false}}'`.

  | Result | Command |
  | :--- | :--- |
  | Pareto frontier, 1k / 1k | `HY4_MODE=chat CONCS="1 2 4 8 16 32 64 96 128 192 256" dfx/sonnet_points.sh TAG` |
  | Best chat revenue (Spec-Bench prompts, 5 draft tokens) | `HY4_MODE=chat K=5 CONCS= SPEC_CONCS="128 192" SPEC_PROMPTS=1440 dfx/sonnet_points.sh TAG`, then `python3 cost_model.py bench_hy4/sweep_TAG specbench` |
  | Best agent revenue (64 warm-started sessions, 750 s) | `HY4_MODE=agent dfx/offload_drive.sh TAG`, then `python3 report/collect.py KIT EVALS report/measured.json agent_sessions` for the 300 s to 700 s window (it reads the runs named FPQ96a and FPQ96b) |
- `dfly/serve_env.sh RUN_DIR [args]` adds the expert placement in
  `runs/kCO/placement.json`, tcmalloc and the phased profiler. The placement
  spreads experts that the same small steps touch across chips. In
  `runs/kCO/`, `record_routes.patch` records each step's experts,
  `step_load.py` sends the calibration load and `place.py` fits it.
- `sc2/serve.sh RUN_DIR [args]` adds a 34,816-token context, and
  `dfx/session.sh` serves through it. With `SRC=DIR`, it serves the source
  tree in `DIR` ahead of the editable install.

## Scripts behind each result

| Result | Scripts |
| :--- | :--- |
| Accuracy and the smoke test | `smoke_test.py`, `evals.py` (MMLU-Pro, ARC-Challenge, U-MATH), `umath_rejudge.py`, `run_evals.sh` |
| Concurrency sweep with 1k, 8k, 16k and 32k inputs (the Pareto frontier) | `dfx/sonnet_points.sh`, `bench_sweep.sh`, `dfly/bench_specbench.sh`, `sweep_tables.py`, `plot_pareto.py` |
| Same outputs at concurrency 1 | `dfx/sonnet_points.sh` with `CHECK=1`, `dfx/same_outputs.py` |
| Revenue and cost of serving | `cost_model.py` |
| Standard tasks with the final configuration | `dfx/qf2_drive.sh`, `dfx/qb_cmds.sh`, `dfx/client.py`, `dfx/pairscore.py` |
| The drafter's optional token memory on HumanEval prompts | `dfx/memory_drive.sh`, `dfx/he_cmds.sh`, `dfx/pairscore.py` |
| Prefix caching on Claude Code sessions | `dfx/agentic_drive.sh`, `dfx/agentic_cmds.sh`, `dfx/agentic_replay.py` (the replay client and the output comparison), `dfx/agentic_pool.py` (its token pool), `agentic_tables.py` |
| Agent sessions with the KV store in host memory | `dfx/offload_drive.sh`, `report/collect.py` (`agent_sessions`) |
| Prompt sets for the tasks and for the drafter's training | `dfx/make_tasks.py`, `dfx/make_specbench.py`, `dfx/make_fresh.py`, `dfx/make_fresh2.py`, `dfx/make_holdout.py`, `dfx/make_val.py`, `dfx/make_train.py`; `scripts/hy4_flash_train_dfly_correction.py` trains the correction |
| [`docs/reports/hy4_flash_tpu_v6e.md`](https://github.com/OswaldHe/vllm-torchtpu/blob/hy4-flash-v6e/docs/reports/hy4_flash_tpu_v6e.md) (on `hy4-flash-v6e`) | `report/collect.py` (sweeps and profiles into `report/measured.json`), `report/curated.json` (numbers copied from the development log and the SparseCore experiment reports), `report/figures.py`, `report/diagrams.py` and `report/animations.py` (the charts and GIFs, with the plot environment above), `report/check_text.py` (fails on a date, a clock time or a commit hash before the appendix, and on a missing image) |

`dfx/sonnet_points.sh` takes `AFTER` (a command to run against the server
before it stops, such as `evals.py`), `SPEC_CONCS` (Spec-Bench prompts at
those concurrencies) and `PROFILE_CONC` (a profile of a full step).
`dfx/client.py` is the streaming client of the standard-task runs. It
computes TTFT and TPOT the way `vllm bench serve` does, keeps each
request's token IDs and reads the server's speculative-decoding counters.
`dfx/session.sh NAME "ENV=..." CMDFILE` serves one configuration, runs the
command file against it and stops the server.

## Earlier experiments

The development log describes each optimization step with the commit that
made it and the script that measured it. It is the model README on the
`hy4-flash-v6e` branch of <https://github.com/OswaldHe/vllm-torchtpu>. Those
commits, and the scripts of the steps that this folder doesn't hold, are on
that branch.
