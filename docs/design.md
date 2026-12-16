# Technical design

Status: draft, M0 scope. This document describes the architecture, interfaces and technical decisions that implement the [requirements](requirements.md) (v1.1 draft). Work items and checks are in [milestones.md](milestones.md) and [test-plan.md](test-plan.md); environment and versions are in [setup.md](setup.md). Later milestones add sections (disturbances and bank in M2, training and mitigations in M1–M3) when their design is needed; the interfaces below are chosen so those additions do not change them.

**Markers:** **[unverified]** = depends on an artifact, version or behaviour not yet checked; **[decided]** = recorded decision with its date; **[open]** = a decision point listed in milestones.md.

---

## 1. Design principles

1. **Standard tools first.** Packaging with `pyproject.toml`; dependencies from lock files; tests with pytest; configuration with Hydra/OmegaConf (as upstream); CI with GitHub Actions. No custom mechanism where a mature one exists.
2. **Generated files never enter the repository.** Every run writes under `outputs/` (git-ignored). Tests write to pytest's temporary directories.
3. **Upstream code is pinned, not edited.** The reference RL implementation is a git submodule at a fixed commit; local changes are patch files (NFR-COD-02).
4. **Robot- and task-specific code sits behind one adapter.** Research machinery (snapshots, disturbances, banks, evaluation, recording) talks only to the task interface, so the FR3 track adds an adapter, not a rewrite.
5. **State-based policies, one observer camera [decided 2026-11-17, D-2, FR-POL-04].** No camera is a policy input. One fixed third-person camera records videos and never feeds the policy. Which camera is used, and the tooling choices in this document (CI service, lock tools, configuration system), are candidates until tested and recorded in setup.md.
6. **Reproducibility by construction.** A run is specified by its seeds, config, git and submodule commits, artifact hashes and environment lock files; its manifest records the actual runtime environment (FR-TRK-01). On the same backend this aims at exact repetition; across backends it does not, and reproducibility is judged by the requirements' predeclared statistical comparison (NFR-REP-02, NFR-REP-03), not bitwise identity.

## 2. Repository layout (target for M0)

```
afterslip/                     Python package (src layout below is equivalent; flat chosen for simplicity)
  __init__.py
  tasks/
    interface.py               TaskInterface protocol, Snapshot type (§3, §4)
    robosuite_can.py           Core adapter: robosuite PickPlaceCan, Panda, OSC_POSE
  recording/
    recorder.py                ObserverRecorder: offscreen frames -> MP4 + metadata (§5)
  policies/
    base.py                    Policy protocol, reset/reconstruction rule (§6)
  eval/
    episodes.py                episode runner, per-episode JSONL records (§7)
  runs.py                      run record: manifest (commit, config, seed, input hashes, hardware), log, summary (§8)
configs/                       Hydra configs (task, recorder, eval)
tests/
  conftest.py                  shared fixtures: seeds, environment factory, generated fixture bank (§9)
  unit/  integration/  smoke/
third_party/
  ReinFlow/                    git submodule, pinned commit [to add at 0.2a]
outputs/                       git-ignored: runs, videos, logs, manifests
pyproject.toml                 package metadata, tool configuration (pytest, ruff, mypy)
environment.yml, conda-lock.yml, requirements-*.lock    environment definition (setup.md §4)
```

`pytest.ini` (current) moves into `pyproject.toml` under `[tool.pytest.ini_options]` when the package is created (0.0b).

## 3. Task interface (FR-ENV-03, -05; milestone 0.2c)

### 3.1 Purpose

A Gymnasium-style wrapper that is the **only** way training, evaluation, snapshot and recording code touch the simulator. It hides robosuite (Core) or plain MuJoCo (FR3) behind one contract.

### 3.2 Contract

```python
class TaskInterface(Protocol):
    horizon: int                         # H, from the task's standard horizon (FR-ENV-05)
    action_dim: int                      # 7 for Can with OSC_POSE (6 pose deltas + gripper) [unverified for π₀]
    control_freq_hz: float               # 20 for robosuite Can

    def reset(self, seed: int) -> Observation: ...
    def step(self, action: np.ndarray) -> StepResult: ...
    def get_state(self) -> Snapshot: ...          # §4
    def set_state(self, snapshot: Snapshot) -> Observation: ...
    def render(self, camera: str, width: int, height: int) -> np.ndarray: ...   # §5; must not change state

@dataclass(frozen=True)
class StepResult:
    observation: Observation             # dict[str, np.ndarray], low-dimensional state only (FR-POL-04)
    reward: float                        # benchmark sparse success reward (FR-RL-02)
    success: bool                        # benchmark's own success predicate, every step (FR-ENV-05)
    timeout: bool                        # step count reached H without success
    info: dict
```

Decisions inside the contract:

| Topic | Decision | Reason |
|---|---|---|
| Episode end | Candidate: end on `success` or `timeout`; reaching H without success is a failure (requirements §4). Whether the benchmark and the released checkpoint's evaluation also end early on success, or run to H, is **[unverified]** and is checked at 0.2b; the interface follows the benchmark's and checkpoint's convention, recorded in the config mapping | Success rates must be comparable with the released figure (FR-POL-01) |
| Observation | Dict of named low-dimensional arrays; key names and order come from the π₀ config (FR-ART-03) **[unverified until 0.2b]** | The policy adapter maps keys; the task never reorders |
| Seeding | `reset(seed)` seeds every random source the task uses, including robosuite's global-NumPy placement sampler | Seeded resets are the basis of fixed test seeds; robosuite uses `np.random` globally, a known pitfall |
| Rendering | `render` reads the simulator only | Recording must not change the trajectory (§5) |
| Gym vs Gymnasium | Candidate: our interface is Gymnasium-style; upstream uses `gym==0.22` and its own Robomimic environment wrapper. Whether a thin adapter can reproduce the upstream wrapper's behaviour (observation processing, action scaling, episode end) is **[unverified]**; equivalence is tested against the released checkpoint at 0.2b/0.3c before our interface is used for evaluation | Avoid editing upstream code without assuming equivalence |

### 3.3 Core adapter: `RobosuiteCanTask`

Wraps `robosuite.make("PickPlaceCan", robots="Panda", controller_configs=OSC_POSE, control_freq=20, horizon=300, use_camera_obs=False, has_offscreen_renderer=True)`. Values come from config and must match the π₀ config at 0.2b. Known so far (setup.md §7): action dim 7, observation keys include `robot0_eef_pos`, `robot0_eef_quat`, `robot0_gripper_qpos`, `Can_pos`, `Can_quat`.

### 3.4 FR3 adapter (F0/F1, later)

Plain MuJoCo (`mujoco` bindings), a project scene file that includes the Menagerie FR3 model unmodified, adds one fixed observer camera, and later a hand at `attachment_site` and the sorting scene. Same `TaskInterface`; no robosuite dependency.

## 4. Snapshot (FR-ENV-04, NFR-REP-03; milestones 0.4b, 2.1)

### 4.1 Requirement recap

A snapshot must restore the environment so that replaying the same actions reproduces the same trajectory exactly on the same backend. It contains environment state and the pre-intervention observation/action history, and **never** policy-internal state.

### 4.2 Evidence so far

The smoke test `test_sim_state_only_snapshot_round_trip` shows that restoring robosuite's `sim.get_state()` (time, qpos, qvel only) does **not** reproduce the continuation: the difference appears from the first replayed step (≈ 0.037). The cause is not yet isolated (0.4b).

### 4.3 Candidate state components (to be confirmed by the 0.4b spike)

| Group | Candidate contents | Why it may matter |
|---|---|---|
| Physics | `time`, `qpos`, `qvel`, `act`, `ctrl`, warm-start accelerations | `MjSimState` in robosuite 1.4.1 holds only time, qpos and qvel |
| Controller | operational-space controller goal pose and orientation reference, interpolator state, gripper controller state | robosuite controllers keep goals between steps outside the physics state |
| Environment | step counter, elapsed time, done flag, task flags (object placed) | Affects horizon and success bookkeeping |
| Randomness | environment RNG state(s), including the global NumPy RNG if used during stepping | Noise or sampling after restore |
| History | last k observations and actions (k from the π₀ config; `cond_steps` 1 upstream suggests k = 1) **[unverified]** | FR-DIS-10 policy re-initialisation |
| Metadata | schema version, task name, source seed, step index, creation commit | Validation and provenance |

FR-ENV-04 already **requires** the snapshot to hold simulator state, task state, controller internal state, environment RNG states, intervention metadata and the last-k observation and action history. The schema therefore keeps all of these groups regardless of the spike's outcome. The spike determines **how** each group is captured and restored in robosuite (which attributes, in what order, and what must be re-derived after restoring), and whether further components (e.g. warm-start accelerations) are also needed for exact repetition. **The 0.4b exercise is a hands-on learning task**: the table above is the search space for the capture method, not the answer.

Two properties are tested separately:
1. **Restore identity:** immediately after `set_state(s)`, `get_state()` returns a snapshot equal to `s` in every required field.
2. **Replay identity:** from a restored snapshot, the same actions reproduce the original continuation exactly on the same backend.

### 4.4 Format

- In-memory (increment D2, milestone 0.4b): the frozen dataclass `Snapshot` in `afterslip/tasks/interface.py`, with the groups `physics`, `task`, `controller`, `rng`, `obs_history`, `action_history` and `metadata` (`schema_version`, task, seed, step, `intervention`). A snapshot is an independent copy of the environment state.
- **History semantics:** only what happened in the current episode, never padded. After reset: the reset observation and no actions. After n steps: `min(k, n + 1)` observations and `min(k, n)` actions, oldest first; `action_history[-1]` produced `obs_history[-1]`.
- **Intervention metadata:** `metadata["intervention"]` is `None` until the disturbance code calls `record_intervention(...)` in an episode; it is then stored by `get_state`, cleared by `reset` and restored by `set_state`.
- **Scope of D2:** in-memory snapshots on one backend, verified by restore identity and by replay identity of observations and hidden state (qpos, qvel, controller goal) at every step (test-plan T0.11). Serialization to disk and hashing follow in M2 (milestone 2.1, test-plan T2.1).
- **Open limitation:** robosuite draws object placements from NumPy's global RNG, which every environment in a process shares. Saving and restoring it is exact for one environment; with several environments in one process (e.g. vectorized rollouts, FR-ENV-06) their draws interleave. Untested; to be resolved before vectorized bank generation (M2), e.g. one environment per process.
- On disk (banks, M2): one compressed `.npz` per snapshot or one per bank file, plus a JSON manifest. Hashes are computed over a canonical serialization of the arrays (sorted keys, fixed dtype and byte order), not over file bytes, so compression changes do not change identity (test-plan T2.4).
- No pickle, so files are portable and safe to load.

## 5. Observer recording (FR-EVAL-06; milestone 0.3e)

### 5.1 Contract

```python
class ObserverRecorder:
    def __init__(self, camera: str, width: int, height: int, fps: float, out_dir: Path): ...
    def start(self, episode_meta: EpisodeMeta) -> None: ...
    def capture(self, task: TaskInterface) -> None: ...       # one frame per control step
    def finish(self) -> VideoRecord: ...                       # writes MP4 + JSON sidecar
```

### 5.2 Decisions

| Topic | Decision |
|---|---|
| Camera | One fixed observer camera **[decided D-2]**. Candidate for Core: robosuite `agentview`; FR3: a fixed camera defined in the project scene file. Final camera name and pose recorded in config and metadata |
| Frame rate | One frame per control step, fps = control frequency (20) |
| Resolution | 256×256 routine evidence; 512×512 demos (config) |
| Encoding | imageio + imageio-ffmpeg, H.264 MP4 |
| Orientation | Frames from robosuite 1.4.1 `MjSim.render` were vertically flipped on macOS; the adapter returns upright frames, so the recorder never flips **[verify per platform]** |
| Side effects | Rendering must not change simulator state or any RNG; a test compares trajectories with and without recording |
| Metadata sidecar | episode or bank-state ID, seed, policy checkpoint hash, suite, camera name and pose, fps, resolution, backend, frame count, episode length, git commit, encoder (FFmpeg version actually used) |
| Location | `outputs/<run>/videos/<episode_id>.mp4` and `.json` |
| Cost | Rendering lowers throughput, so training does not record; evaluation records only the configured subset |

## 6. Policy interface (FR-ART-03, FR-DIS-10, FR-POL-04)

```python
class Policy(Protocol):
    def reset(self) -> None: ...                               # clear internal state and pending action chunk
    def act(self, observation: Observation) -> np.ndarray: ... # returns one action for the current step
    def warm_start(self, obs_history: list[Observation], act_history: list[np.ndarray]) -> None: ...
```

- The π₀ adapter wraps the upstream model: input key order and normalization from the released config; action chunking handled inside the adapter (execute `act_steps` actions per chunk, replan afterwards).
- **Reconstruction rule (FR-DIS-10):** at a disturbed-episode start, `reset()`, then `warm_start()` with the stored history, discard any pending chunk, replan.
- Toy policies (constant, seeded random) implement the same protocol for harness tests.
- Loading checks (test T0.5): observation keys and order, normalization shapes, action dimension, chunk length, history steps, denoising steps, and no image inputs.

## 7. Episode records (FR-EVAL-04 subset; milestone 0.3b)

One JSON line per episode under `outputs/<run>/episodes.jsonl`:

`episode_id, suite, seed, bank_state_id (null for nominal), policy_hash, success, steps, timeout, video (path or null), git_commit`

Fields for disturbances and re-grasps are added in M2 without renaming these.

Implemented for the nominal evaluation (`afterslip/evaluation/nominal.py`, 0.3b), with two additions from the M0 protocol: `policy_seed` (reset seed + 1000000, applied to a PyTorch generator only) and `error` (an episode that raised is recorded, never replaced). `episode_id` is `<suite>-<seed>`; `suite` is `m0-validation` or `trial`.

### 7.1 Evaluating any checkpoint (milestone 1.7, FR-EVAL-07)

One command evaluates a supported project checkpoint, pretraining or fine-tuning:

```
python -m afterslip.evaluation.nominal --checkpoint <file or fine-tuning run folder> [--episodes n]
make eval-can CHECKPOINT=<file or fine-tuning run folder> [EPISODES=n]
```

A fine-tuning run folder means its latest complete checkpoint, chosen as a resume chooses it (§8.1). Anything else is refused, never evaluated approximately. Decided 2026-12-09 by the project lead and product manager:

- **Seeds.** The M0 validation seeds 100000–100199, for fine-tuned checkpoints too, so both policies meet the same scenes (`docs/seeds.md`). Trials (`--episodes n`) use fixture seeds; final-test seeds are never used.
- **No verdict for a fine-tuned checkpoint.** The record gives the success rate and its 95% Wilson interval, with π₀'s M0 result (`reports/M0.md`) as context; `pass_threshold` and `passed` are `null`. A claim of improvement needs its own paired analysis.
- **A pretraining checkpoint** is accepted only as `<run>/checkpoint/last.pt` and is evaluated through its run, exactly as `--run` does, with the M0 verdict and provenance checks.

**Two kinds of checkpoint, one network.** The evaluator builds upstream's `ReFlow` from `configs/pretrain/can_reflow_mlp_state.yaml`; its only weights are `network.<k>`, one `FlowMLP` (3 × 512 residual MLP; input 23-D state; 4 × 7 action chunk; 32-D time embedding). `afterslip/evaluation/policies.py` reads them from either kind:

| kind | file | keys at the top | network weights |
|---|---|---|---|
| pretraining | `<run>/checkpoint/last.pt` | `epoch`, `model`, `ema` | `state["ema"]`: `network.<k>` (the EMA weights the M0 protocol fixed) |
| fine-tuning | `<run>/checkpoints/step_*.pt`, `final_step_*.pt` | `format`, `model`, …, `compatibility` | `state["model"]["actor_ft.policy.<k>"]`, renamed to `network.<k>` |
| upstream fine-tuning | `<run>/upstream/checkpoint/last.pt` | `itr`, `model`, … | not supported: refused |

A fine-tuning checkpoint's `model` is the whole PPO agent: `actor_ft.policy` (the fine-tuned network, the one evaluated), `actor_ft.explore_noise_net` (exploration noise, training only), `actor_old` (the frozen π₀) and `critic`. Fine-tuning has no EMA: it starts from π₀'s EMA weights and tunes `actor_ft.policy` directly. The kind is decided from the keys only.

**Why one evaluator is right for both.** Upstream's action for a fine-tuned policy in evaluation mode (`PPOFlow.get_actions(eval_mode=True)`, `third_party/ReinFlow/model/flow/ft_ppo/ppoflow.py`) is: initial noise z ~ N(0, I); one flow step `x = z + v(z, t=0, state)` with `actor_ft.policy`'s velocity; clamp to [−1, 1]; no exploration noise. That is `ReFlow.sample(inference_steps=1, z=z)` with that network. Observations and actions are scaled identically (upstream's `robomimic_lowdim` wrapper, `clamp_obs` off). The one deliberate difference: upstream draws z from the global torch generator, the protocol from a generator seeded per episode (reset seed + 1,000,000). An integration test checks that, on a tiny fine-tuned checkpoint, the two give equal actions for the same sampled states and initial noise.

**Checked before loading, and before any run folder exists** (`Policy.__init__`, in this order), so a refusal names its real cause and leaves no evidence behind:

1. the kind: an unknown layout, or a fine-tuning `format` other than this code's, is refused;
2. the architecture: a fine-tuning checkpoint records its network's resolved config (`compatibility["model"]["policy"]`), which must equal the evaluator's `model.network`; every difference is named. A strict load alone compares names and shapes, so a setting without weights (`activation_type`, `residual_style`) would load cleanly and run a different function;
3. the normalization file: its sha256 must equal the one the fine-tuning checkpoint recorded (`compatibility["normalization_sha256"]`). Another file feeds the network numbers it was never trained on and scales its actions wrongly, without any error. A pretraining checkpoint records none; its expected hash comes from its run or the selection, as in M0;
4. a strict load of the network weights: every key must match.

**The record** (`manifest.json` `config`; `summary.json` `result`) uses the pretraining names where the meaning is the same, so later analysis (1.4) reads either:

| entry | example (fine-tuning) | meaning |
|---|---|---|
| `checkpoint_kind`, `weights` | `"finetuning"`, `"actor_ft.policy"` | which network ran (`"pretraining"`, `"ema"` for π₀) |
| `finetuning_run`, `finetuning_run_check` (pretraining: `pretraining_run`) | `<run>`, or `null`; how it was inferred, or why not | the run the checkpoint is inferred to come from, where its manifest and learning curve are; an inference, not a verified source (below) |
| `checkpoint`, `checkpoint_sha256` | | the exact file; always recorded, and what identifies the evaluated policy |
| `training_progress` | `{"completed_iterations", "env_steps", "final", "base_policy_sha256"}` | where on the learning curve, and built on which π₀ (pretraining: `{"epoch"}`) |
| `normalization_sha256`, `normalization_expected_sha256`, `normalization_provenance` | equal hashes; `"recorded by the fine-tuning checkpoint"` | what was checked, against whose record |
| `pass_threshold`, `passed` | `null`, `null` | no verdict for fine-tuned checkpoints |

**Which run a fine-tuning checkpoint came from.** A checkpoint file does not name its run, and `--checkpoint` accepts a file anywhere, for example a copied or renamed one. So `finetuning_run` names a run only when one can be inferred: the file is where fine-tuning writes it (`<run>/checkpoints/step_*.pt` or `final_step_*.pt`) and that run's `manifest.json` records the same base policy and normalization file (sha256) as the checkpoint's own compatibility record. `finetuning_run_check` then begins "inferred, not verified"; otherwise `finetuning_run` is `null` and the check says why ("unknown: …"). The checkpoint's path and sha256 always identify what was evaluated. The run is an inferred candidate, never a verified source: two runs can share both input hashes, so a file placed into another run's `checkpoints/` folder cannot be told apart. Verifying it would need the checkpoint to name its run, a change to the checkpoint format (§8.1), and is not part of 1.7.

**Not covered:** evaluating upstream's own fine-tuning checkpoints or other architectures; learning curves (§7.2); a statistical comparison between π₀ and a fine-tuned policy.

### 7.2 Learning curves (milestone 1.4, FR-TRK-04 nominal)

A learning curve is the nominal validation success rate of the checkpoints a fine-tuning run saved, against the env steps each was trained for, with π₀ as the step-0 reference. **Decided 2026-12-11 by the project lead** (proposal reviewed by the product manager):

- **After training, from the saved checkpoints.** Each point is evaluated from its checkpoint file by the evaluator of §7.1, after training or on another machine, never inside the training loop. An evaluation iteration inside training adds no env steps and breaks the counter invariant of §8.1, which is why fine-tuning refuses `val_freq`; upstream's in-training evaluation also draws its noise and scenes differently. Evaluating on the same CPU while training would also slow the training and distort its recorded timings, the basis of the compute projection (1.11).
- **Episodes per point (provisional, recorded with every curve).** 50 validation episodes at each intermediate point and 200 at the final point, configurable. A point's 95% Wilson interval at n = 50 spans about 0.79–0.96 around a 90% success rate (n = 200: 0.85–0.93), so a plateau is not declared from an apparent small change; an unclear point can be evaluated again with more episodes at no training cost.
- **One curve per line of training.** A curve follows resumes back from the run named (§7.2.1), so an interrupted run and its continuations make one curve.
- **Scope.** Nominal curves only in M1; FR-TRK-04's disturbed curves follow once the disturbance suite exists (M2/M3).

**Seeds.** A point uses a **seed set**: `validation`, the first n seeds of 100000–100199, or `fixture`, for tests only, recorded and plotted as a trial. One curve never mixes the two; final-test seeds are never used. The sets are nested: intermediate points use seeds 100000–100049, and the final point uses those 50 plus 150 more (100050–100199). Common seeds make the points more comparable, since they start from the same scenes; they do not make the trajectories identical (the policies act differently from the first step), nor do they prove that a difference between points comes from the policy alone: chance remains. Each point's 95% Wilson interval describes the uncertainty of that point's success rate only; it is not an interval for the difference between two points, which would need its own paired analysis.

#### 7.2.1 Which checkpoints make one curve (`afterslip.evaluation.curve.lineage`)

The command is given the latest run of a line, the tip. A resumed run's manifest records its source checkpoint (`inputs.resume_checkpoint`: absolute path and sha256; §8.1). When that file is at `<parent>/checkpoints/<checkpoint name>` and `<parent>` holds a run record, `<parent>` is taken as the candidate run it came from; the walk repeats until a run is new (`config.resume` null). The walk goes only from a run to its source, so it yields one unbranched line. The parent is inferred from the file's location, as in §7.1, not proven: the checks below (the recorded sha256, and equal compatibility records) detect the mismatches they name, and nothing more; they cannot exclude a file placed into another run's folder with the same settings and inputs, and how often an inferred parent could be wrong has not been measured.

| case | result |
|---|---|
| a source checkpoint missing, or its sha256 differing from the one recorded | the whole curve is refused before anything is evaluated or written, naming the link |
| checkpoints of a parent run after the step its child resumed from | `abandoned`: listed in the curve's record, never plotted |
| a source outside any run's `checkpoints/` folder (copied or renamed) | the line starts at that file, with `start` "unknown: …": its earlier history is unknown |
| a compatibility record (§8.1) differing from the last point's | refused, naming every difference |
| a checkpoint whose recorded env steps differ from its file name's (renamed or copied over), in any run on the walk, abandoned ones and resume sources included | refused, naming the file: the name places the point and decides the cut |
| two points with equal env steps, a loop, no checkpoint at all, a folder that is not a fine-tuning run | refused |

Partial `….pt.tmp` files are never points. π₀ is the base policy every point records (`compatibility.base_policy_sha256`); its file is the tip's `inputs.base_policy`, and its sha256 must equal that record.

#### 7.2.2 Evaluating the points, the figure and the command (`build_curve`, `plot_curve`, `main`)

The evaluator takes the seeds to use (`nominal.evaluate`, `evaluate_checkpoint`: `seeds=`); a seed list must be all validation or all fixture seeds (`seed_set_of`), every record names its `seed_set`, and only the protocol's full list of 200 is a protocol run (π₀'s verdict needs all of them).

`build_curve` checks everything first (the lineage, π₀ against it, the seed set and counts), so a refusal writes nothing; then it evaluates π₀, through its pretraining run with M0's provenance checks (`expected_checkpoint` = the lineage's base policy hash), and every point of the line, each into its own folder:

```
<curve>/curve.json                      lineage (runs, start, abandoned), π₀, settings, "complete"
<curve>/curve.jsonl                     one row per point: π₀ first, then by env steps
<curve>/points/base_policy/attempt-1/   an evaluation run record (§8): manifest, episodes, summary
<curve>/points/step_000120000/attempt-1/
<curve>/points/step_000120000/attempt-2/   a new attempt: the earlier one is never touched
```

- **Reuse only on an identical protocol.** A completed attempt is reused only if the fingerprint of its recorded protocol equals the planned one: the sha256 of canonical JSON (sorted keys, fixed separators) holding the checkpoint and normalization sha256, the seed set, first and last seed and count, inference steps, policy seed offset, device, the code and ReinFlow commits and the modified flag, and the library versions the run record lists (Python, torch, NumPy, MuJoCo, robosuite, robomimic). Settings that are constants in the code (horizon, task and environment configuration) are fixed by the commit, and the network by the checkpoint's hash. Also required: `status: complete`; a summary result with every field a row reads (episodes completed as planned, checkpoint sha256 and seed set as planned, successes), whose rate and Wilson interval are those the evaluator computes from the counts (finite numbers, interval rounded as the evaluator rounds it); exactly as many episode records as planned, each readable, with the planned seeds in the planned order, the planned checkpoint's hash, a boolean success and no error, adding up to the summary's successes; and code that was not modified, neither then nor now (`modified` must be `false`; unknown counts as modified). Anything else is evaluated again, into the next attempt folder (one above the highest number so far); a damaged or incomplete record (unreadable JSON, missing entries) is not reused and does not stop the build, and is kept as it is. These are consistency checks: they find damaged, cut-short and contradictory records, not a record rewritten consistently by hand (the point folders are evidence kept for inspection, not signed); episode fields other than those named are not checked.
- **Outcomes per point.** Reused; evaluated (`complete`); `refused`: the evaluator refused the checkpoint before its run folder existed, recorded with the reason, and the curve goes on; `failed`: an episode error stopped the run (protocol step 4), and the curve goes on. An interruption (Ctrl-C) stops the command: the run records itself as interrupted, `curve.jsonl` is not rewritten, and the next build evaluates that point again into a new attempt. `curve.json`'s `complete` is false unless every row is complete.
- **`curve.jsonl`** rows (`label`, `env_steps`, `checkpoint`, `checkpoint_sha256`, `folder`, `status`, `seed_set`, `episodes`, `successes`, `success_rate`, `wilson_95`, `reused`; `reason` when refused) are read back from each point's `summary.json`, never taken from memory, and the file is rebuilt at the end of every build (temporary file, then rename): it is an index, and the point folders are the evidence.
- **The figure** (`curve.png`) is drawn from `curve.json` and `curve.jsonl` only: success rate against env steps from 0, each checkpoint with its Wilson interval and episode count, π₀'s rate as a dashed level with its interval as a band, rows without a result named rather than plotted, and a trial (fixture seeds) labelled as one. What it shows is decided in a pure function (`plot_data`, tested value by value) and only drawn by `plot_curve`. Error bars are the distances to the interval's ends (`rate − low`, `high − rate`): a Wilson interval is not symmetric. M0's 200-episode result is context for the report, not part of the figure, since it is not in the curve's record.

Command: `python -m afterslip.evaluation.curve --run <latest run> [--out <curve folder>] [--episodes 50] [--final-episodes 200] [--trial] [--device cpu]`, or `make curve-can RUN=… [OUT=…] [EPISODES=…] [FINAL_EPISODES=…] [TRIAL=1]`; a new curve goes under `outputs/eval/can-curve/<YYYY-MM-DD_HH-MM-SS>/`, and `--out <curve folder>` continues an earlier one. `--trial` uses fixture seeds; no other seed set can be named.

### 7.3 Action divergence from π₀ (milestone 1.8, FR-EVAL-05)

**Question.** How much has fine-tuning changed the actions the policy chooses, in the situations π₀ itself meets in nominal conditions? A secondary metric (requirements §7.2), read next to ΔS_nom: a larger divergence alone says nothing about whether the policy improved, only how far it moved.

**Why it needs a definition.** Both policies are stochastic flow policies: for one observation the network turns a noise sample `z` (4 actions × 7 dimensions) into an action chunk in one inference step (§7.1). An action is therefore a distribution, with no tractable likelihood, so a KL divergence is not available. The metric compares the two policies **on the same noise**.

**Decided 2026-12-14 by the project lead** (proposal and options reviewed with the product manager for theory support, precedent and effort; N and K provisional, recorded with every result):

- **States: frozen from π₀'s own validation rollouts.** π₀ is rolled out on the first N validation seeds (N = 20: 100000–100019) exactly as the evaluator runs an episode (`nominal.run_episode`: same task, same policy seed per episode), and the observation is recorded at every **chunk boundary**, the moment a new chunk is sampled (env steps 0, 4, 8, …). The set is built once, written to `states.npz` (raw 23-dimensional observation vectors, before normalization, with each state's seed and step) in its own run record, and its sha256 recorded; every checkpoint is compared on that file. Validation seeds only; the fixture seeds for tests only (as §7.2); never test seeds.
- **Noise: paired.** K = 8 noise samples per state from one fixed generator seed, the **same** `z` given to π₀ and to the checkpoint (common random numbers): identical policies give exactly 0, and the variance is far lower than comparing independent samples.
- **Units and steps.** Actions in the network's **normalized space [−1, 1]** (after its clip, before conversion to environment units), so position and gripper dimensions are comparable; all 4 **planned** actions of each chunk. Every planned action is executed unless the episode ends in the middle of a chunk; the metric compares what each policy plans at the same state, so the whole chunk counts.
- **Metric of record: paired MSD.** For state s, draw k, chunk step t and action component j: `δ = a_ckpt(s, z_k)[t, j] − a_π₀(s, z_k)[t, j]`. The **mean squared difference per action component**, `MSD_j = mean over s, k, t of δ²` (7 numbers), and their mean `MSD` (the value of record); `RMS = √MSD` is reported alongside, in normalized action units, for reading. Toy check (T1.8): identical policies give 0; a policy offset by a constant vector c gives `MSD_j = c_j²` exactly. **Theory:** shared noise is one coupling of the two action distributions, and the expected squared distance under any coupling is at least the squared 2-Wasserstein distance, so `W₂² / 28 ≤ E[paired MSD]` per state (the 28 coordinates of a chunk); 8 draws estimate that expectation. The reverse does not hold: a policy that maps z where π₀ maps −z can have the same action distribution and a large MSD.
- **Exploratory cross-check: energy distance, from the same draws.** Per state, with `X_k = a_ckpt(s, z_k)` and `Y_l = a_π₀(s, z_l)` as 28-vectors, the U-statistic `ED(s) = 2·mean_{k≠l} ‖X_k − Y_l‖ − mean_{k≠l} ‖X_k − X_l‖ − mean_{k≠l} ‖Y_k − Y_l‖`, averaged over states like MSD. Same-draw pairs (k = l) are excluded, so the cross term uses independent noise, and no extra network call is needed; identical policies give exactly 0. It measures change in the action *distribution* (behaviour), which MSD bounds from above but does not equal. Estimates are kept **signed**: with 8 draws per state the estimate is noisy and can be negative even when the distributions differ (a synthetic check gave negative values in 5 of 20 repeats), so a value near zero is **inconclusive**. A large MSD with a small ED means the mapping changed more than the behaviour.
- **Uncertainty.** A descriptive 95% percentile interval for `MSD` and for `ED` from 1,000 bootstrap replicates that resample **episodes** (all states of a seed together, repeated episodes kept), recomputing the pooled state mean each time from cached per-episode sums and counts: states of one episode are correlated, and resampling them alone would understate the uncertainty (the cluster idea of requirements §7.3). It describes sampling of states and noise for **one** checkpoint, not variation between training seeds (milestone 1.6, requirements §7.3).
- **Checking K before the comparison protocol is frozen.** On the first full-length fine-tuning checkpoint, two runs with independent noise seeds (two blocks of 8 draws on the same states) are compared; if MSD, ED or their intervals would change a conclusion, K is increased. π₀ against itself cannot test K (it is 0 for any K).
- **Refusals.** The reference policy must be the state set's own π₀ (sha256 as recorded); the checkpoint must record π₀ as its base policy (`compatibility.base_policy_sha256`); both must use the same normalization file; a state file whose sha256 differs from its record is refused.

#### 7.3.1 Building the state set (`afterslip.evaluation.divergence`)

```
outputs/eval/can-divergence-states/<YYYY-MM-DD_HH-MM-SS>/
    manifest.json   the run's settings: checkpoint and normalization sha256, seed set, seeds
    states.npz      states (n, 23) float64, seeds (n,), steps (n,): in rollout order
    summary.json    "complete"; n_states, n_episodes, states_sha256, episodes' steps and outcome
```

`collect_states` rolls one episode and returns its chunk-boundary states; `build_state_set` runs it for each seed inside a run record (§8) and writes `states.npz` (temporary file, then rename); `load_state_set` reads it back and refuses a file whose sha256 differs from the summary. An episode that raises is not recorded as a partial state set: the build fails and its record says so.

The rollout is the evaluator's own, so the set holds the states π₀ meets in nominal validation conditions: any difference (another policy generator seed, another stop rule) would change the distribution without showing it, and a test requires the same length and outcome as `nominal.run_episode` on the same seed. A state is recorded before each chunk is sampled, so an episode of L env steps has ⌈L/4⌉ states; one that succeeds at step 10 has states at 0, 4 and 8, one that times out at step 8 has states at 0 and 4.

#### 7.3.2 The metric

`Policy.normalized_chunks(states, z)` (`nominal.py`) is the network on a batch of observation vectors and a given noise tensor, returning chunks in [−1, 1]; `Policy.chunk` calls it for one observation. Upstream's sampler adds to its noise tensor in place, so it works on a copy: the same noise is given to the second policy.

`divergence(reference, candidate, states, episodes, draws, noise_seed)` takes two such chunk functions, so the same code runs on the real networks and on hand-made toy policies:

- `paired_noise`: one tensor (n, K, 4, 7), fixed by its seed, for both policies;
- `paired_chunks`: one batched call per policy, each state repeated K times;
- `state_terms`: per state, the squared paired difference per component (n, 7) and the energy-distance U-statistic (n,), from all K × K distances with the k = l pairs masked out;
- `episode_bootstrap`: per-episode sums and counts computed once; each replicate draws episodes with replacement and divides the drawn sums by the drawn counts; 2.5th and 97.5th percentiles;
- the result (`Divergence`): `msd_per_component`, `msd`, `rms`, `msd_interval`, `energy`, `energy_interval`, `n_states`, `n_episodes`, `draws`, plain numbers ready for JSON.

#### 7.3.3 Measuring a checkpoint

```bash
make divergence-states-can          # once: the selected π₀ (CHECKPOINT= another); EPISODES=
make divergence-can CHECKPOINT=<checkpoint or fine-tuning run folder> STATES=<state set folder>
```

```
outputs/eval/can-divergence/<YYYY-MM-DD_HH-MM-SS>/
    manifest.json   settings (states, reference, checkpoint and normalization sha256; draws,
                    noise seed, bootstrap replicates and seed; the checkpoint's progress);
                    inputs: reference, checkpoint, states.npz, normalization file
    summary.json    "complete"; the settings and every field of the result
```

`measure` refuses everything it can before the run folder exists: fewer than 2 draws (the energy distance needs pairs k ≠ l), a changed state set, and the three refusals above (`check_pair`, `PairError`). A refused comparison therefore leaves no folder that could later be mistaken for a measurement. The reference defaults to the π₀ file the state set's own record names and is checked by sha256, not by path, so a moved file is accepted and an overwritten one is not. A run folder given as `CHECKPOINT=` means its latest complete checkpoint, as for `make eval-can`. The recorded `progress` (env steps, iterations) places each checkpoint on its run's training axis.

The K check of §7.3 is two measurements of one checkpoint, the second with `NOISE_SEED=1`. Checkpoints are compared with each other only at the same noise seed and on the same state set.

## 8. Run manifest and outputs (FR-TRK-01, -02)

Each run directory `outputs/<YYYYMMDD-HHMMSS>-<name>/` contains the resolved config, `manifest.json` (git commit and dirty flag, submodule commit, platform, CPU/GPU, backend, Python and key package versions via `importlib.metadata`, start and end time), logs, episode records and videos. The manifest is written with standard library tools only.

**Implemented (0.3b, `afterslip/runs.py`):** pretraining and evaluation runs write `manifest.json` at the start (commit, branch, modified flag, submodule commit, command, resolved config, device, versions, platform), `console.log` (stdout and stderr as they happen) and `summary.json` at the end (`status`: complete, interrupted or failed, with error, duration, result, and the progress reached by a run that stopped early). Results are therefore read from the run folder, never copied from a terminal. Run folders: pretraining under `outputs/reinflow/log/…` (upstream's layout), evaluation under `outputs/eval/can-nominal/<YYYY-MM-DD_HH-MM-SS>/`.

**What every run records (milestone 1.2, FR-TRK-01):**

| FR-TRK-01 item | file | key |
|---|---|---|
| config | `manifest.json` | `config` (the run's resolved settings) |
| git commit | `manifest.json` | `code.commit`, `code.modified`, `code.reinflow_commit` |
| artifact hashes | `manifest.json` | `inputs.<name>.sha256`, with `inputs.<name>.path` (absolute) |
| seed | `manifest.json` | `seed` |
| hardware | `manifest.json` | `hardware`: `cpu`, `logical_cpus`, `memory_bytes`, `accelerators.cuda` (device names), `accelerators.mps` |
| OS | `manifest.json` | `machine.platform`; `system.macos` or `system.apt` |
| backend | `manifest.json` | `device`: fine-tuning records the device chosen by `resolve_device` (never `auto`); pretraining, evaluation and smoke record the device string they were given, as passed to torch |
| library versions | `manifest.json` | `versions` |
| environment steps | `summary.json` | `result.env_steps` (fine-tuning) |
| wall-clock | `summary.json` | `duration_s`; per-iteration times in `result.iterations` (fine-tuning) |

`seed` and `inputs` mean different things per run kind:

| kind | `seed` | `inputs` |
|---|---|---|
| pretraining | `cfg.seed`: seeds torch, NumPy and the data loader | `training_data` (`train.npz`), `normalization` |
| fine-tuning | `cfg.seed`: environment *i* is seeded once with `seed + i`; also seeds torch and NumPy in the main process | `base_policy` (π₀'s checkpoint), `normalization` |
| evaluation, smoke | `null`: each episode has its own seed, listed in `config` | `policy` (the evaluated checkpoint), `normalization` |

Input files are hashed before the run folder is created, so a missing file stops the run with nothing written. Hardware is probed without any network service; a probe that fails records `null` rather than a guess, and `accelerators.cuda` is `[]` when torch reports no CUDA. Existing keys (`config`, `machine`) are unchanged.

**Device (milestone 1.5, NFR-PORT-02):** the config names the device (`cpu`, `mps`, `cuda`, `cuda:N` or `auto`); `afterslip.device.resolve_device` turns it into the device actually used before the manifest is written, so a record never says "auto". An unavailable or unknown device is refused, never replaced: a measurement must belong to the device that was asked for. `tpu` is a listed option, refused as not supported yet (it needs `torch_xla`; reasons in `afterslip/device.py`). Fine-tuning uses it; pretraining and evaluation still pass the device string to torch unchanged. Upstream code that assumes float64 on the device is adapted in our launcher, not in the submodule (`afterslip.upstream.finetune.float32_dataset`). Which device is fastest depends on the workload and is measured, not assumed (setup.md §6.6).

### 8.1 Checkpoints and resume (milestone 1.3, FR-RL-06)

Fine-tuning runs for hours, so it writes checkpoints at fixed environment-step intervals and can continue from one. The pinned upstream code saves and resumes, but not well enough to rely on (`train_ppo_flow_agent.py`, `train_ppo_agent.py`):

| # | upstream behaviour | effect |
|---|---|---|
| 1 | a checkpoint saved after iteration k stores `itr = k`; resume starts the loop at k | iteration k runs twice; the step counter counts it twice |
| 2 | learning-rate schedulers are saved but not loaded | the cosine schedule restarts from warm-up |
| 3 | `n_train_itr += itr` on resume | a resumed run trains another full `n_train_itr`, not up to the planned total |
| 4 | the running reward scaler and the random-number generators are not saved | the scaler starts empty; random streams restart |
| 5 | the first iteration after a resume is forced into evaluation mode | one iteration with no update and no counted steps |
| 6 | `last.pt` every iteration and `state_{itr}.pt` at `save_model_freq` | intervals in iterations, not environment steps; files outside the run record |

Upstream stays unmodified: `afterslip.upstream.finetune` replaces the agent's `save_model` and wraps its `prepare_run` (instance attributes only, like the other runtime wrappers there), and `afterslip/checkpoints.py` holds the logic. Decided 2026-12-09 by the project lead and product manager:

- **Interval.** `train.checkpoint_every_env_steps`, in environment steps (one action in one environment; upstream's `cnt_train_step` counts the same). One iteration is `n_steps × n_envs × act_steps` env steps (60,000 in the Can config), and a checkpoint can only be written between iterations, so the interval must be a whole number of iterations; anything else is refused before the run folder exists, never rounded. Runs that evaluate during training (`val_freq` within the run) are refused too: an evaluation iteration adds no env steps and would break the counter invariant below.
- **Files.** `<run>/checkpoints/step_%09d.pt` at every boundary, and `final_step_%09d.pt` at the end only if the end is not a boundary. Nine zero-padded digits keep names in step order within each prefix. Upstream's `checkpoint/` folder stays empty.
- **Contents.** A dict that loads with `torch.load(..., weights_only=True)`: format number, counters (`completed_iterations`, `env_steps`, `env_steps_per_iteration`, with `env_steps == completed_iterations × env_steps_per_iteration` checked on write and on load), device type, model, both optimizers and learning-rate schedulers, the running reward scaler's statistics, the main process's generator states (Python, NumPy, torch CPU and the device's) in plain form, and the compatibility record. Layout: the module docstring of `afterslip/checkpoints.py`.
- **Writes** go to a temporary file in the same folder, then `os.replace`: a crash leaves no checkpoint or a whole one. An error or Ctrl-C removes the temporary file; a hard kill (SIGKILL) can leave a partial `….pt.tmp`, which is never chosen for a resume. An existing checkpoint is never replaced.
- **Resume** (`--resume <checkpoint or run folder>`; a folder means its latest checkpoint by env steps) runs into a **new** run folder. Before that folder exists, the checkpoint is loaded and checked (format, same device type, counters), its compatibility record must equal the current run's (problem dimensions, `env`, `model` and `train` settings including the planned total, and the sha256 of the base policy and normalization file; the device string, checkpoint interval and logging settings may differ), and a run with no iterations left is refused. Right after upstream's `prepare_run`, the counters, model (strict), optimizers, schedulers, reward scaler and, last, the generators are restored, so the run continues with the next iteration to the planned total.
- **Not restored:** the environment processes' generators and episodes in progress. Every environment starts a new episode, seeded as at the start of a run. A resumed run continues the same training but is not a bit-exact replay of an uninterrupted one, and its manifest says so.

What a fine-tuning run records about checkpoints and resume:

| file | key |
|---|---|
| `manifest.json` | `config.checkpoint_every_env_steps`, `config.env_steps_per_iteration` |
| `manifest.json` | `config.resume`: `null` for a new run; for a resumed run the source `checkpoint`, its `completed_iterations` and `env_steps`, `restored` (what the checkpoint held and was put back) and `not_restored` (with reasons) |
| `manifest.json` | `inputs.resume_checkpoint`: the source checkpoint's path and sha256 (resumed runs only) |
| `summary.json` | `result.checkpoints`: the files this run wrote; `result.env_steps` counts this run's steps only |

### 8.2 Training-seed studies (milestone 1.6, FR-RL-07)

E1 and every later RL comparison train one fixed configuration once per training seed (FR-EVAL-03: at least five). A **study** is that set of runs: one folder, one configuration, one table of launches. FR-RL-07 applies to every training run: a run that crashes or diverges is kept, and a restart uses a new seed that is reported. Requirements §10 M1 adds E1's own seed policy: five launches; while fewer than five have completed, fresh seeds are added up to eight launches; a shortfall below five completions is raised for review. Decided 2026-12-14 by the project lead, on a joint recommendation of the architect and the product manager, **for M1's E1 study**. The fixed seed list and the cap of eight launches are E1's policy, not a rule for later milestones: those document their own seed policy (T1.6), and requirements §7.3 assumes independent training seeds across compared variants unless a pairing is justified, so a later study does not reuse E1's list by default.

- **Seeds, fixed in advance (D1).** In E1, launch *k* = 0 … 7 uses training seed 300000 + 1000·*k*. A run seeds its environments `seed … seed + n_envs − 1` (docs/seeds.md), so runs of one study never share an environment seed as long as `n_envs` ≤ 1000, which is checked before anything is written. Since the list is fixed, a failed seed's slot is taken for good: it can never be quietly replaced.
- **Outcomes, read from the run records (D2).** Each launch's outcome comes from its latest run folder's `summary.json` and checkpoints (`afterslip.study.run_outcome`), never typed by hand. The runner acts on its own only where the record proves what happened:

| record | outcome | runner |
|---|---|---|
| `complete`, final checkpoint with finite weights | completed | counts, whatever its success rate |
| `complete`, non-finite weights in the final checkpoint | failed: diverged | a fresh seed if needed |
| `failed`: an exception, including `TimeLimitReached` | failed | a fresh seed if needed |
| `interrupted` (Ctrl-C), latest checkpoint not final | paused | continued on the next start: same launch and seed, `--resume` into a new run folder |
| anything else: no `summary.json` (still running, killed, power loss), interrupted before the first checkpoint or after the final one, `complete` without a final checkpoint | held | nothing is launched until a person resolves it |

  A checkpoint is final when it holds exactly the planned number of iterations, whatever its file name (a budget that ends on a checkpoint boundary writes a regular `step_*` file); a checkpoint with more iterations belongs to another budget and is refused. A held launch is resolved with a reason, under the study lock, by one of: `continue` (needs a verified non-final checkpoint), `failed`, or `complete` (needs a verified final checkpoint with finite weights, from a run whose manifest records the launch's seed and whose checkpoint records the study's training settings; the run's own record is kept as it is, a separate reconciliation file says its summary is reconstructed and its per-iteration timings are lost, and the `resolve` line names the checkpoint and its sha256). A launch without a usable checkpoint can only be resolved as failed: starting the same seed again from scratch would be a restart, and restarts use a new seed (FR-RL-07). A resolution never overrides what a record proves, and it is checked against the files every time the table is derived: if the checkpoint it relied on has gone, or a `complete` resolution's checkpoint is no longer the one it named with the same sha256, the launch is held again. Ctrl-C stops the whole invocation; nothing is launched after it.
- **Surviving interruption (D3).** `launches.jsonl` is append-only: a line is written, flushed and synced **before** its run starts (launch number, seed, run folder; "continue" lines name the checkpoint), and resolutions are appended too. The table is derived from the log and the run folders on every start, so a runner killed at any moment is rebuilt from what is on disk, and starting it again never launches anything twice. A study lock held by the running process, from before the study is created or checked, refuses a second runner, a resolution and a table refresh on the same study, so a running job is never mistaken for a dead one. A study whose recorded settings differ from the current configuration is refused, so one study never mixes two experiments; since every launch builds its config again (the selected policy is looked up and its hashes checked), its settings are compared with the study's before anything is logged and again before it trains. A shortfall is declared only when all eight launches have ended (none paused or held): launch eight can still be continued.
- **Divergence (D4).** A divergence that crashes is a failure; one that completes with non-finite weights is recorded as failed: diverged; a completed run with poor performance counts as completed.

- **One code version per study, and launches in sessions (2026-12-16, before E1).** The first launch freezes the commits of the project and of the ReinFlow submodule in `code.json`. Before each launch and continuation is logged, the runner refuses a checkout at another commit, tracked files with local changes, or a commit it cannot read; switching branches between two launches would otherwise train seeds with different code. The check reads the checkout, so files git does not track are not seen. `table` and `resolve` work from any commit. `--launches N` (`LAUNCHES=N`) starts at most N new launches per invocation, whatever their outcome, so a study can be split into sessions; a continuation keeps its launch's slot and is not counted, and 0 only finishes a paused launch. The limit only changes when launches run, not which seeds they use.

Study folder (`afterslip/study.py` module docstring):

| file | content |
|---|---|
| `study.json` | the fixed settings, written once at the start |
| `code.json` | the commits of the project and of ReinFlow, written once before the first launch |
| `launches.jsonl` | append-only: `launch`, `continue` and `resolve` lines |
| `runs/<run>/` | one fine-tuning run record (§8, §8.1) per `launch` or `continue` line |
| `runs/<run>/reconciled.json` | only in a run resolved `complete`: the checkpoint it relies on and why; the run's own record is left as it is |
| `table.json`, `table.md` | the derived table: each launch's seed, runs, outcome and reason; launches, completions, failures, open launches and the shortfall flag (T1.9) |

The study runs with `python -m afterslip.upstream.seed_study run|resolve|table STUDY [overrides]` (`make seeds-can`, `make seed-resolve-can`, `make seed-table-can`). Every launch is a fine-tuning run from the selected policy with the launch's seed. The study's settings are the seed policy plus the settings a resume must match (`checkpoints.compatibility`), so the device and the checkpoint interval may differ between launches, and the training may not.

The log, one JSON object per line in the order things happened; run folders and checkpoints are relative to the study:

```json
{"event": "launch",   "launch": 0, "seed": 300000, "run": "runs/00-300000"}
{"event": "continue", "launch": 0, "run": "runs/00-300000-c1", "checkpoint": "runs/00-300000/checkpoints/step_000120000.pt"}
{"event": "resolve",  "launch": 3, "as": "failed", "reason": "killed by the OS: out of memory"}
```

Reading the log refuses, with the file and line, anything this code did not write: a cut last line, a launch out of order or with another seed than its slot's, a continuation or resolution of a launch never started, an unknown resolution or event, and a run folder named twice. An outcome uses only a run's `summary.json` (`status`, `error`) and its latest complete checkpoint (`completed_iterations`, and the float tensors of `model` checked for NaN and inf); a partial `….pt.tmp` is never read.

Why this order and these limits:

- **The log line comes before the run.** If the machine dies one second into a run, the log already names its launch and seed, so the next start never hands out that slot again. The reverse order could leave an unlogged run whose slot is launched a second time, a silent restart.
- **A resolution is logged last.** `reconciled.json` is written first and the `resolve` line after it, so a crash in between leaves the launch held and the reconciliation is simply written again; a logged completion is always backed by its file.
- **The study lock** is the operating system's exclusive lock (`flock`) on `<study>/lock`, a file that is never removed. The kernel releases it when the holder exits or dies, even by SIGKILL or a power loss, so there is no stale lock, no takeover and no window between creating the file and owning it. The file holds the holder's process id, for the message only. It works on local file systems on macOS and Linux; a study on a network file system is not supported. `resolve` and the table refresh take the same lock, so a run that is still going is never resolved.
- **The device is not a study setting**, as for a resume. Each run's manifest records the device it ran on, so a report can check whether launches ran on different devices.

## 9. Testing architecture

| Topic | Decision |
|---|---|
| Runner | pytest, markers `unit`, `integration`, `smoke`; strict xfail |
| Missing dependencies | Never skipped: a broken environment is a failure |
| Fixtures (`tests/conftest.py`) | fixture seeds from `fixtures/env_seeds.yaml` (committed input); a session-scoped **generated fixture bank** built from those seeds into a temporary directory by the same code as real banks; toy policies |
| Data separation | Unit, integration and smoke tests and their fixtures never read validation or test seeds or banks. Protocol evaluations defined in the test plan (e.g. T0.8, T2.11, T3.3) read validation or test data exactly as the test plan specifies, and test data only after the design lock |
| CI | Candidate: GitHub Actions running lint, type check and unit tests on every push, and integration and smoke tests on Linux CPU (NFR-PORT-03) **[open, 0.0c]** |
| Determinism tests | snapshot round trip (T0.11), rendering has no side effects (§5.2), seeded reset gives identical initial state |

## 10. Artifact and environment verification (milestones 0.1, 0.2a, 0.2b)

1. **Upstream code (0.2a):** ReinFlow is a git submodule at commit `e722e15`, installed without its dependencies; the versions it requires and our deviations are in setup.md §2.2. **Verified:** the Robomimic Can path does not need `mujoco-py` with robomimic v0.4.0 (PyPI 0.3.0 does need it). Upstream modules are imported only after `afterslip.upstream.configure_reinflow()` (T0.4).
2. **State-based checkpoint (0.2b) [decided D-2]:** find the state-based Can configuration and checkpoint in the upstream release; record source URL, file hash and license in `ARTIFACTS.md`. Only image-based Can configs have been read so far **[unverified]**. The §6.1.1 decision table applies as written: **Path 1** needs a licensed state-based checkpoint whose reproduction passes; **Path 2** (pretrain a state-based π₀) needs **verified, licensed demonstrations** with low-dimensional observations, and its feasibility (configuration, compute) is assessed rather than assumed; if no licensed demonstrations exist, **Path 3** applies: work stops and a re-scope decision is requested. A missing checkpoint alone does not establish that Path 2 is feasible.
   **Finding (2026-11-19):** upstream has no state-based 1-ReFlow configuration for Can, and the released Can checkpoint is image-based (ARTIFACTS.md §3). Under D-2, Path 1 is therefore unavailable from this source. **Decided 2026-11-19 by the project lead: keep D-2 and follow Path 2**, pretraining a state-based 1-ReFlow π₀ with the upstream pretraining code on licensed low-dimensional Can demonstrations (FR-POL-03), subject to verifying those demonstrations (0.2b).
   **Demonstrations (decided 2026-11-19 by the project lead, product manager and architect, conditionally):** the robomimic v1.5 proficient-human Can file (MIT; recorded with robosuite 1.5.1) is used in robosuite 1.4.1. Only its recorded states and actions are used: robosuite 1.5.1 orders and defines the 14-D `object` observation differently, so every observation is regenerated from the states in our environment (`afterslip/data/can_demos.py`, `make data-can`); normalization statistics come from robomimic's `train` mask only, and its `valid` demos are held out. Conditions, each a committed check: the file's hash; regenerated robot observations equal the recorded ones (≤ 1e-6); the observation order equals the live environment (within the one-substep kinematic lag of a step's observation, about 1e-5); actions aligned with observations; and the open-loop replay comparison (`scripts/demo_replay/`: 193/200 in robosuite 1.4.1, 187–189/200 in robosuite 1.5.1, with similar end-effector drift). These do not establish equal fidelity; the decisive check is the pretrained policy's success under FR-POL-03. If that fails, migrating to robosuite 1.5.1 is the fallback.
3. **Config mapping (0.2b):** a table from the released config to our task settings (observation keys, normalization file, action dimension, `horizon_steps`, `act_steps`, `cond_steps`, denoising steps, control frequency, horizon). A test asserts each value.
   **State-based config (0.2b, Path 2):** `configs/pretrain/can_reflow_mlp_state.yaml`, run with `make pretrain-can` (`afterslip.upstream.pretrain`). Each value is asserted by `tests/integration/test_pretrain_config.py`:

   | Parameter | Value | Source |
   |---|---|---|
   | Observation | 23-D: `robot0_eef_pos`, `robot0_eef_quat`, `robot0_gripper_qpos`, `object` (regenerated, robosuite 1.4.1) | upstream state-based Can configs (`obs_dim` 23); `afterslip/data/can_demos.py` |
   | Normalization | min–max to [-1, 1], train demos only (`normalization.npz`) | upstream converter's mapping; split from robomimic masks |
   | Action | 7-D OSC_POSE delta + gripper, normalized to [-1, 1] | task; `can.json` controller |
   | `horizon_steps` / `act_steps` | 4 / 4 | upstream Can image ReFlow and state diffusion configs; fine-tuning config |
   | `cond_steps` | 1 (no observation history) | upstream Can configs |
   | Model | ReFlow with `FlowMLP`, ReLU, residual, no layer norm | upstream state ReFlow config (Robomimic Transport) |
   | Width / time embedding | `mlp_dims` [512, 512, 512], `time_dim` 32 | upstream Can image ReFlow config (Transport uses 1024 for a larger task) |
   | Denoising steps (max) | 100 | upstream Can ReFlow configs |
   | Optimizer | lr 1e-4, weight decay 1e-6, cosine schedule (2000 steps, warm-up 100, min 1e-5), EMA 0.995, 2000 epochs, batch 256 | upstream Can image ReFlow config |
   | Environment | PickPlaceCan, Panda, OSC_POSE, 20 Hz, horizon 300 | `can.json`, fine-tuning config, `CanTaskConfig` |
   | Logging | local only (`wandb: null`); no evaluation during pretraining (`test_in_mujoco: false`) | FR-TRK-02; evaluation follows the FR-POL-03 protocol |
   | Held-out validation | robomimic's 20 `valid` demos (`val.npz`), scored after training by `afterslip.upstream.pretrain`: mean flow loss of the final checkpoint (model and EMA weights; 5 passes, fixed seed), written to `<logdir>/heldout_validation.json` | upstream's validation is not used: it only splits the training file at random (`train.train_split`), and its code path fails at the pinned commit (`with torch.no_grad:` without a call) |

   Measured on CPU (macOS arm64): about 0.5 s per batch of 64, so a full 2000-epoch run is a GPU job (estimate at 0.7).

   **Use of the held-out loss before policy evaluation:** it is a diagnostic reported with each pretrained checkpoint, next to the training loss; a held-out loss far above the training loss indicates overfitting to the 180 training demos and is raised before the policy is evaluated. It does not select the policy: the checkpoint to evaluate (the final one, unless the FR-POL-03 protocol fixed in 0.3a says otherwise) and the success threshold are fixed before any evaluation run, so evaluation results never feed back into the choice.
   **State-based fine-tuning config (0.7 pilot, M1):** `configs/finetune/can_ppo_reflow_mlp_state.yaml`, run by `afterslip.upstream.finetune`. Upstream has no state-based Can fine-tuning config, so this one is **derived, not published**: the structure comes from upstream's only state-based Robomimic ReFlow PPO config (`cfg/robomimic/finetune/transport/ft_ppo_reflow_mlp.yaml`), the hyperparameters from upstream's Can ReFlow PPO config (`cfg/robomimic/finetune/can/ft_ppo_reflow_mlp_img.yaml`). Where the two differ, the Can values are a project choice.

   | Parameter | Value | Source |
   |---|---|---|
   | Agent, actor, critic | `TrainPPOFlowAgent`, `PPOFlow` with `FlowMLP` actor, `CriticObs` critic [256, 256, 256] Mish | Transport (state) |
   | Actor width | [512, 512, 512], the pretrained network | our pretraining config |
   | Base policy | the selected policy (`make select-policy`), EMA weights, both hashes checked | M0 protocol; upstream loads EMA |
   | Environment | `can.json` with the `robomimic_lowdim` wrapper (23-D, our normalization file) and `multi_step` (4 actions per chunk, horizon 300) | Transport (wrappers); equivalence to the evaluation task: `tests/integration/test_env_equivalence.py` |
   | Denoising steps | 1 (`denoising_steps`, `ft_denoising_steps`) | Can |
   | Exploration noise | std 0.08–0.14, scheduler `learn`, time-independent, noise net [256, 256, 256] | Can (Transport: `learn_decay`, time-dependent, [128, 128]) |
   | Rollout | 15,000 chunks per iteration (60,000 env steps): `n_steps` 1500 chunks per environment, 151 iterations, 2 critic warm-up | Can's 50 × 300 chunks per iteration (decided 2026-12-15, 1.9) |
   | Environments | 10 in parallel (upstream 50); `logprob_batch_size` 500 must be divisible by it | project choice for a 12-core laptop; `n_steps` keeps the iteration size |
   | PPO | γ 0.999, GAE λ 0.95, batch 7,500, 5 epochs, target KL 1e-2, `clip_ploss_coef` 0.01, base 0.001, rate 3 | Can, except batch and epochs: Can's 100 optimizer steps of 7,500 samples per iteration (its image agent accumulates 15 × 500 and repeats each chunk 5×; the state agent steps on every minibatch and repeats 10×; decided 2026-12-15, 1.9) |
   | Learning rates | actor 2e-5 (cosine to 1e-5), critic 6.5e-4 (cosine to 3e-4), no weight decay | Can (Transport: actor 4.5e-5, critic decay 1e-5) |
   | Initial environment seeds | `seed` 300000: environment i is seeded once with 300000 + i (training range, docs/seeds.md); later resets continue its stream | project |
   | Logging | local only (`wandb: null`), no in-training evaluation (`skip_initial_eval`, `val_freq` never) | FR-TRK-02; evaluation follows the protocol |

   **Provenance record (1.9, FR-RL-01):** `configs/finetune/can_ppo_reflow_mlp_state.provenance.yaml` lists every leaf key of the config. A key is either taken unchanged from one of the two upstream files, both pinned by path and full submodule commit, or holds a local value with the value itself, the source it deviates from (none for keys no upstream file has) and a reason. Upstream Can keys the config does not have are listed as dropped, with a reason. Configs are compared unresolved, so `${...}` paths and timestamps are stable placeholders, and values only match with equal types (`1`, `1.0` and `True` differ). `afterslip.upstream.provenance.check` lists every disagreement: a key without an entry or an entry without a key, a source value that changed, a local value edited after its reason was written, a "deviation" equal to upstream, an upstream key neither used nor dropped, a dropped key still in use. `tests/integration/test_finetune_provenance.py` requires none, and that the submodule is at the pinned commit. `python -m afterslip.upstream.provenance` checks the same and prints the table (sources, one row per key, dropped keys) for the M1 report (1.11).

   **The update size (decided 2026-12-15, 1.9):** both upstream configs set `repeat_samples`, so every chunk is drawn several times per epoch, and the two upstream agents differ in code, not only in YAML. Can's image agent (`train_ppo_flow_img_agent.py`) repeats each chunk 5 times and steps the optimizers every `grad_accumulate` 15 minibatches of 500: 15,000 chunks × 5 × 10 epochs = 750,000 samples in 100 optimizer steps of 7,500. The state agent we run (`train_ppo_flow_agent.py`) repeats each chunk 10 times and steps on every minibatch, so batch 7,500 and 5 epochs give the same nominal 750,000 samples and 100 steps (before the KL early stop and without the critic-only warm-up iterations). Remaining differences: upstream sums 15 minibatch losses where we average one batch (Adam is scale-invariant up to its ε), each epoch reshuffles 150,000 draws instead of 75,000, and the KL early stop is checked every 7,500 samples instead of every 500. On an M2 Pro CPU one step of 7,500 took 71 ms (microbenchmark; under 1 GB), about 7 s of updates per iteration against 26 s for batch 500 with 10 epochs; measured in training (1.5b): 7.9 s (setup.md §6.6).

   **Workers (1.5b, FR-ENV-06):** `env.n_envs` is the worker count. Upstream's `AsyncVectorEnv` runs one process per environment, sends each its action chunk and waits for all of them, so a step takes as long as its slowest environment. The separate processes also keep the episodes independent: robosuite places the can from NumPy's global generator, and each process has its own. `afterslip.upstream.workers.replay` checks this by replaying fixed actions per seed; a seed must give exactly the same observations, rewards and done flags alone and next to others, including after its episode ends and the environment resets. The actions are fixed in advance because a policy call on N observations can differ in the last float bits from N calls on one. Whole training runs with different worker counts are not expected to match: they start from different sets of seeds. The worker count must divide `logprob_batch_size` (500). `scripts/compute/finetune_pilot.py` measures 1, 5 and 10 workers at equal work, 15,000 chunks per iteration, and reports rollout speedup and efficiency (speedup divided by workers) separately from wall time, because the PPO update does not run in the workers. It projects E1's time from the 10-worker row only, the setting E1 uses, and projects nothing if that run is not complete.

   **Training and evaluation environments (checked 2026-12-02, fixture seeds):** controllers, observation order and normalization, action mapping, success signal and horizon are the same. Two known differences, asserted by the test: upstream's `can.json` names the damping keys for an older robosuite, so its damping-ratio *limit* is 100 instead of 10 (unused with fixed impedance); and the policy input is float32 in both. With identical float32 actions, four of five seeds give bit-identical 300-step episodes; one diverges after step 90 by at most 1.5e-3 (normalized), because the two environments are built by different code and MuJoCo's solver warm start differs by about 1e-11 after reset, which contacts amplify. Each environment is deterministic by itself.

4. **Licenses (0.1):** robosuite, robomimic and their datasets, ReinFlow code and checkpoints, Menagerie FR3 (Apache-2.0 file observed), each verified individually.

## 11. First demonstrable increments (M0)

Each increment is small, testable and ends in something visible. They are ordered so each builds on the last; none needs π₀ until D3.

| # | Increment | Milestone items | Visible result | Checks |
|---|---|---|---|---|
| D1 | Package skeleton + task interface v0 + observer recorder v0 | 0.0b, 0.2c, 0.3e | A video of a seeded random-action Can episode recorded through our own interface, with its metadata sidecar | T0.6, T0.15; rendering has no side effects |
| D2 | Snapshot spike | 0.4b | New full-snapshot tests (restore identity and replay identity) passing. The existing simulator-state-only diagnostic stays a separate test; it is expected to keep failing, because simulator state alone is not the full snapshot, and its xfail marker is only revisited if its own behaviour changes | T0.11 |
| D3 | π₀ loaded and evaluated | 0.2a, 0.2b, 0.3b | A video of π₀ performing Can on fixture seeds; episode JSONL | T0.5, T0.7 |
| D4 | Scripted controller | 0.5a | A video of the scripted pick-and-place; measured success rate | T0.12 |

D1 is proposed as the first hands-on implementation task. A code skeleton (interfaces, docstrings, `NotImplementedError` bodies, tests that define done) is prepared once this design is reviewed.

## 12. Dependencies and risks for M0

| Risk | Effect | Mitigation |
|---|---|---|
| No licensed state-based Can checkpoint | Path 2 if licensed demonstrations are verified (pretraining effort and compute); Path 3 and a re-scope decision if not | Detected at 0.2b; demonstrations verified under 0.1 before Path 2 is chosen |
| Snapshot cannot be made exact | Bank-based evaluation design at risk | Spike (D2) early; candidate components in §4.3 |
| Upstream gym/robosuite versions conflict with ours | Install blocked | Pin to upstream versions; adapter at the training boundary |
| macOS rendering or upstream code differ from Linux | Smoke test results differ by platform | Linux CPU is the reference platform (CI); macOS outcomes recorded separately |

## 13. Requirement coverage of this design

| Requirement | Section |
|---|---|
| FR-ENV-01, -03, -05 | §3 |
| FR-ENV-04, NFR-REP-03 | §4 |
| FR-EVAL-06 | §5 |
| FR-ART-03, FR-DIS-10, FR-POL-04 | §6 |
| FR-EVAL-04 (subset) | §7 |
| FR-EVAL-07 | §7.1 |
| FR-TRK-04 (nominal) | §7.2 |
| FR-EVAL-05 | §7.3 |
| FR-TRK-01, -02 | §8 |
| FR-RL-06 | §8.1 |
| FR-RL-07 | §8.2 |
| NFR-COD-01, NFR-PORT-03 | §9 |
| FR-ART-01, -02, NFR-COD-02, NFR-LIC-01 | §10 |
| NFR-PORT-01, -02 | §1, §2, §8 (device selection) |
