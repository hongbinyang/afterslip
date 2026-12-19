# M2 decision: learning rates across training budgets

**The project lead selected O for ReinFlow.** Keep the E1 starting rates by setting a fixed
offset of 151 scheduler steps for both optimizers, independent of the training
budget. Keep plots independent of the live training state.
The scratch baseline needs its own documented schedule and the same environment-step
budget. This decision leaves the M1 records unchanged.

## Why the budget changes the learning rate today

At ReinFlow `e722e15`, under `agent/finetune/reinflow/`,
`train_ppo_agent.py` calls `visualize_lr` during setup. The plot advances both
live schedulers by `n_train_itr` and resets only `CustomScheduler`. The
[Can configuration](../configs/finetune/can_ppo_reflow_mlp_state.yaml) uses
cosine warm restarts with a 100-step cycle and a 10-step warmup. Both the cycle
length and peak rate stay constant across restarts.

A 50-iteration launch therefore starts at position 50. A 100-iteration launch
starts at 0. Even their first updates differ, so comparing the two endpoints
changes both the number of updates and their rates.

In E1 (project `7f6958c`), 151 planned iterations put both schedulers at
position 51 before training. In `train_ppo_flow_agent.py`, the optimizer updates
precede the scheduler steps. The critic advances each iteration and the actor
skips the first two. After n completed iterations, the stored counters are
151 + n for the critic and 151 + max(0, n − 2) for the actor. All 80 saved
training checkpoints across the five seeds agree. At 3M steps (n = 50), the
actor and critic counters are 199 and 201. At 6M they are 249 and 251.
The misses near 6M do not establish a restart effect.

## Two choices for 3M steps

Rates below are computed from the cosine schedule, averaged once per eligible
iteration (48 actor, 50 critic). They describe the configured rates, not the
size of the resulting parameter changes.

| Start | First actor rate | Mean actor rate | Mean critic rate |
|---|---:|---:|---:|
| E1 offset (151 steps) | 1.570 × 10⁻⁵ | 1.221 × 10⁻⁵ | 3.742 × 10⁻⁴ |
| Fresh warmup (0 steps) | 1.000 × 10⁻⁵ | 1.783 × 10⁻⁵ | 5.717 × 10⁻⁴ |

The offset keeps the measured E1 rate path and changes fewer variables when
introducing disturbances. Its drawback is that the actor is near its minimum
rate at 3M. A 6M extension includes a restart. Fresh warmup follows the schedule
from its natural beginning and gives a 46% higher average actor rate through
3M. That could help recovery or erode nominal skill. Neither outcome has been
measured. Both choices reach the same peak over a full cycle.

## Implementation and checks

The [launcher](../afterslip/upstream/finetune.py) initializes both cosine
schedulers from `train.lr_start_step`. The manifest records this setting.
On resume, the saved optimizer and scheduler states replace the initial ones.
A checkpoint without the offset remains an evaluation artifact. Its training
settings do not match a new run with an explicit offset.

After any restore, the launcher writes `architecture.log` and previews the
remaining iterations in `test_lr_schedulers.png` using independent scheduler
and optimizer copies. Each iteration in `summary.json` records `actor_lr`
and `critic_lr` before the update. During critic-only warmup `actor_lr` is
null. The recorded rates describe the Can fixed schedule with one optimizer
parameter group per network.

[Schedule checks](../tests/integration/test_lr_schedule.py) cover the following
conditions.

1. In the local wrapper, isolate plotting from live optimizers and schedulers.
   Record the chosen offset, initial rates and reason in config provenance and
   run records. Keep the upstream submodule unchanged.
2. On fixtures, compare the rates actually used before each update for budgets
   of 20, 50 and 100 iterations. Require identical shared prefixes with plotting
   on or off. Check the two critic-only iterations and both restart boundaries.
   For the offset option also compare with the original 151-iteration setup.
3. Restore a checkpoint across a restart boundary. Check optimizer rates,
   scheduler counters and subsequent rate traces against uninterrupted training.
   Apply the offset only on fresh starts. Matching rates alone cannot establish
   bitwise-identical trajectories.
4. Recheck any change to exploration. The current `learn` mode has fixed noise
   bounds. The upstream `learn_decay` and `const_schedule_itr` modes depend on
   planned duration.

Before launching the pilot, record the validation metric, improvement threshold,
nominal retention guard and rule for conflicting results. Compare 3M and 6M on
shared validation IDs for all five seeds of each preset pilot configuration.
Choose one budget for every Core RL variant at design lock. Plan for fresh M3
nominal runs with the chosen offset. E1 manifests describe a 151-iteration
run with implicit plotting behavior. Matching rates alone would not document the
locked configuration for the M3 manifest check (3.4). No test results enter this
decision.

## Decisions

Before the pilot, the architect proposes a separate schedule for the scratch
baseline and the project lead approves it. Record the choice in the pilot plan.

The [M2 plan](milestones.md) records the choice of O.
