# Run cards

Long runs are started by hand on a local machine. Each card gives the exact commands, the expected duration, how to follow progress and stop safely, and what the run writes. Every behaviour below was checked against the code at the time of writing; the check date is given per card.

**Every run records itself** (`afterslip/runs.py`): its run folder gets

- `manifest.json` at the start: git commit and branch, whether the checkout was modified, the upstream submodule's commit, the command, the resolved configuration, device, Python and package versions, machine;
- `console.log`: everything the run prints, as it happens;
- `summary.json` at the end: `status` (`complete`, `interrupted` or `failed`, with the error), duration and the result; for a run that stopped early, the progress reached so far.

Nothing needs to be copied from the terminal: when a run has finished, say so in the room, and the results are read from the run folder.

## Pretraining the state-based Can policy (milestone 0.3d)

Checked 2026-11-22 on an Apple M2 Pro (macOS 26.6), with short runs of the same command; the full run took 50 min 48 s on 2026-11-20.

**Before the first run** (once per checkout):

```bash
git pull --ff-only
git submodule update --init
make sync
make data-can          # downloads 47 MB once, checks its sha256, regenerates the observations
make test              # expected: all pass, 1 xfailed
```

**Start** (from the repository root, in the `afterslip` environment):

```bash
make pretrain-can DEVICE=mps
```

`DEVICE=cpu` also works (about 4 times slower). The configuration is `configs/pretrain/can_reflow_mlp_state.yaml`; any value can be overridden for a trial run, e.g. `python -m afterslip.upstream.pretrain configs/pretrain/can_reflow_mlp_state.yaml device=mps train.n_epochs=5`.

**Expected duration:** about 50 minutes on Apple MPS and about 4 hours on CPU (setup.md §6.6).

**Progress:** a progress bar `n/2000 [elapsed<remaining, s/it]` and, for every batch, `epoch: e/2000=…%, steps: s, loss: …`. In the full run the mean loss went from 1.28 (first epoch) to 0.20 (epoch 100) and 0.127 (last epoch).

**Stop safely:** press Ctrl-C once. The run stops within seconds with `KeyboardInterrupt` (exit code 130) and leaves no processes behind; `summary.json` records `"status": "interrupted"`. The checkpoint of the last finished epoch stays at `checkpoint/last.pt`. An interrupted run is not resumed: start the command again for a fresh run in a new folder.

**Run folder** (all under the git-ignored `outputs/`; nothing is committed):

```
outputs/reinflow/log/robomimic/pretrain/can_pre_reflow_mlp_state_ta4_td100/<YYYY-MM-DD_HH-MM-SS>_42/
  manifest.json, console.log, summary.json   the run's own record
  checkpoint/state_<epoch>.pt                every 500 epochs and at the end (model, EMA, optimizer, scheduler)
  checkpoint/last.pt                         after every epoch; the final one is the policy to evaluate
  heldout_validation.json                    held-out demonstration loss (also in summary.json)
  architecture.log                           network summary
  render/                                    empty (in-training evaluation is off)
```

At the end the launcher prints the held-out report and the run folder. The held-out loss shows how well the policy imitates unseen demonstrations; **it is not a task success rate**. Runs started before 2026-11-22 have no `manifest.json`, `console.log` or `summary.json`.

## Evaluating a pretrained policy (milestone 0.3d, protocol in m0-evaluation-protocol.md)

Checked 2026-11-22 on an Apple M2 Pro with a throwaway 1-epoch checkpoint and trial runs on fixture seeds; the real policy has not been evaluated in any check. On the lead's machine, the latest finished pretraining run is `2026-11-20_16-13-03_42`.

**1. Select the policy** (once per policy; from the repository root, in the `afterslip` environment). The protocol fixes the checkpoint before evaluation, so the evaluation never picks a run by itself; this step records the choice. For the first evaluation, the agreed policy is the run of 2026-11-20 with the checkpoint hash checked on 2026-11-20:

```bash
make select-policy \
  RUN=outputs/reinflow/log/robomimic/pretrain/can_pre_reflow_mlp_state_ta4_td100/2026-11-20_16-13-03_42 \
  CKPT_SHA=1d1989ca10e67c3be8a8689b4641ba5c29f3b5ac1c19629bb2f26043a67058fc \
  NORM_SHA=28ed3a099f45d596926f1af2e379cd388d94396371cd48e3006675a48118d46e
```

It verifies the checkpoint against `CKPT_SHA` and the normalization file against `NORM_SHA`, prints the selection, and records it in `outputs/eval/can-nominal/selected-policy.json` (git-ignored). Any mismatch stops it and nothing is recorded. `RUN` may be left out only when exactly one finished pretraining run exists; with several, it stops and lists them. `NORM_SHA` is needed only for runs from before run records, like this one. An existing selection is kept unless `REPLACE=1` is given.

**2. Evaluate:**

```bash
make eval-can
```

It evaluates the selected policy and first verifies that the checkpoint still has the selected sha256 and that the normalization file has the expected one. `RUN=<pretraining run folder>` evaluates another run explicitly instead (it prints and records that choice). The results always go to a new folder (below).

**Normalization check:** before any seed is used, the harness compares the sha256 of the normalization file it is about to use with the one the policy was trained with: recorded in the pretraining run's `summary.json` (runs since 0.3b) or given as `NORM_SHA`. A mismatch, or a protocol run with no expected hash, stops immediately; no run folder is created.

This runs the approved protocol exactly: 200 episodes on seeds 100000–100199, the checkpoint's final EMA weights, one flow integration step, four actions per chunk, CPU. `EPISODES=5` makes a **trial** instead: the first 5 fixture seeds (0–4), never validation seeds, and no pass/fail verdict.

**Expected duration:** at most about 8 minutes (an episode that fails runs the full 300 steps, about 2.2 s; successful episodes end earlier).

**Progress:** one line per episode, e.g. `episode 17/200 seed 100016: success in 143 steps; successes so far 15/17`.

**Stop safely:** Ctrl-C once. Checked: the run stops with exit code 130, no processes remain, `episodes.jsonl` keeps every finished episode, and `summary.json` records `"status": "interrupted"` with the episodes completed so far. By the protocol, an interrupted or incomplete run is reported as incomplete; agree on a recovery in the room before starting again.

**If an episode raises an error:** the run stops at that episode, keeps its record in `episodes.jsonl`, and `summary.json` records `"status": "failed"` with the error, the progress and no verdict (protocol step 4). Report it in the room; a recovery is agreed before any rerun.

**Run folder:** `outputs/eval/can-nominal/<YYYY-MM-DD_HH-MM-SS>/`, always new: a run refuses to start in a folder that already contains files, so earlier results are never overwritten.

```
manifest.json    the run's record, including the checkpoint and normalization file sha256
console.log      everything printed
episodes.jsonl   one line per seed (design.md §7): episode_id, seed, policy_seed, success, steps,
                 timeout, policy_hash (checkpoint sha256), git_commit, error, ...
summary.json     successes, rate, 95% Wilson interval, "passed" (at least 180 of 200), settings
```

**Normalization provenance for the 2026-11-20 policy (inferred, not recorded by that run):** the pretraining run predates run records, so it did not capture which normalization file it used; the expected hash above is an inference. Checked 2026-11-22: `outputs/reinflow/data/robomimic/can-state/normalization.npz` was written by `make data-can` at 16:12:13, 50 s before the run started, and not modified since; regenerating it from the pinned dataset gives identical arrays (the conversion is deterministic). Its sha256 is `28ed3a099f45d596926f1af2e379cd388d94396371cd48e3006675a48118d46e`, the `NORM_SHA` of step 1; selection and evaluation enforce it and records the provenance as "given on the command line; not recorded by the pretraining run". Do not run `make data-can` again before this evaluation: the arrays would be identical, but the file and its hash would change.

At the end it prints, e.g., `Successes 187/200 = 93.5%, 95% Wilson interval 89.2%-96.2%: PASS`. Below 180 it prints `BELOW THRESHOLD (review per protocol)`: the protocol's review then starts; nothing is re-run or changed before that review.

## CPU smoke check with the pretrained policy (milestone 0.4, T0.10)

Checked 2026-12-02 on an Apple M2 Pro with a throwaway 1-epoch checkpoint (tests) and with the selected policy in a trial folder; no record of the real check exists until the runs below are made.

**What it does** (`afterslip/evaluation/smoke.py`): loads the selected policy (`make select-policy`, as for the evaluation) and checks its checkpoint and normalization hashes; runs 3 episodes on fixture seeds 0, 1, 2; then takes a fixture state on fixture seed 3 after 40 steps, restores it into another scene and continues with the same policy noise. Restore identity: the state read back right after the restore equals the saved snapshot in every group (physics, task, controller, RNG, histories, metadata). Replay identity, checked separately: every later observation equals the uninterrupted run. If the episode ends before step 40, the check stops with an error instead of stepping past the end. Only fixture seeds are used. The state is an in-memory snapshot (design §4.4): serializing and hashing bank states is M2 and is not tested here. Success counts are recorded, not judged; 3 episodes say nothing about the success rate.

**macOS arm64** (from the repository root, in the `afterslip` environment; about 1 minute):

```bash
make smoke-policy
```

**Linux x86-64 CPU** (the gating platform), in a clean Ubuntu 22.04 container, with Docker running and a committed checkout:

```bash
scripts/linux_smoke/run.sh
```

The container sees the checkout read-only, builds the environment from the lock files in its own clone, copies in only the data, the selected pretraining run and the selection record, and writes the run record back to a new folder only: if a folder of the same name already exists on the host, it is left untouched and the script exits with 1. On Apple Silicon it is emulated: most of the time goes to the environment build. The checkpoint is a local artifact, so hosted CI runs the same code with the throwaway checkpoint only (`tests/integration/test_policy_smoke.py`).

**Expected output:** one line per episode, then `Restore identity: True; replay identity: True` and `Smoke check: PASS`; the command exits with 1 if an identity fails.

**Run folder:** `outputs/smoke/<YYYY-MM-DD_HH-MM-SS>/` with `manifest.json` (platform, versions, code revision, hashes), `console.log`, `episodes.jsonl` (the restored episode has `bank_state_id` `fixture-seed3-step40-in-memory`) and `summary.json` (`status`, `state_check` with `restore_differences`, `passed`). A run never writes into a non-empty folder.

## Fine-tuning compute pilot (milestones 0.7, 1.5b)

Run with the full settings on 2026-12-16 on an Apple M2 Pro (results: setup.md §6.6).

**What it does** (`scripts/compute/finetune_pilot.py`, `afterslip/upstream/finetune.py`): fine-tunes the selected policy with upstream ReinFlow PPO for 4 iterations (2 critic warm-up, 2 with actor updates) with 1, 5 and 10 parallel environments (workers), on CPU. Every configuration collects 15,000 chunks x 4 actions = 60,000 environment steps per iteration and makes a nominally equal PPO update, as in the fine-tuning config (the KL early stop can end an update sooner); only the worker count differs. It reports the rollout rate with its speedup and efficiency against 1 worker and, separately, the update time and the wall time per iteration. Iteration 0 is reported as warm-up. The environments' initial seeds come from the training range (300000 onwards; later resets continue each environment's random stream); no evaluation seed is used, and no evaluation runs. It says nothing about whether fine-tuning helps, and its checkpoints are not for evaluation. Nothing is sent over the network (`wandb: null`).

**Run** (from the repository root, in the `afterslip` environment; about 36 minutes on that machine, 25 of them with 1 worker). Leave the machine otherwise idle and plugged in:

```bash
make finetune-pilot
```

Each configuration has a limit of 45 minutes inside the run (it records its progress and stops its environment processes) and an outer deadline 3 minutes later that covers startup and cleanup and terminates the whole process tree. A configuration that fails or hits a limit keeps its record (`summary.json`, or `outer-deadline.json` if the run could not write one), the next one still runs, and the command exits with 1. Its row says `failed` and has no ratios; without a complete 1-worker row, no row has ratios.

**Quick check** (about 1 minute, not a result, projects nothing): `python scripts/compute/finetune_pilot.py --chunks 100`.

**Expected output:** one line per iteration (`iteration 2: 60000 env steps in … s (rollout …, of which environment …; update …)`), then a table per configuration and a projection, e.g. `Projection (cpu-10env): … h per seed at upstream's Can budget (… to … h from the single iterations); … h for 5 seeds, … h for 8`.

**Run folder:** `outputs/finetune-pilot/<YYYY-MM-DD_HH-MM-SS>/` with one run record per configuration (`cpu-1env/`, `cpu-5env/`, `cpu-10env/`: `manifest.json`, `console.log`, `summary.json`, and upstream's own log folder `upstream/`) and `pilot-summary.json` with the table, the machine's load average before each run and the labelled projection. The projection uses the 10-worker configuration only, because E1 runs with 10; if that one is not complete, there is no projection. It uses upstream's Can budget (151 x 50 x 300 x 4 ≈ 9.1M environment steps per seed) only as a reference; the M1 budget is decision 1.10. It excludes the learning-curve evaluation after training and failed or repeated launches. CUDA and Linux training speed are not measured.
