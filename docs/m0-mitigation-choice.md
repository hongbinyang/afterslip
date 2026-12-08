# M0 0.5b: Core mitigation choice

Status: **decided**, 2026-12-07: the project lead chose **M-aux** as the Core mitigation. This document records the comparison and its rationale (milestones 0.5b, requirements FR-RL-04).

Core runs **M-none** (plain fine-tuning) and **one** mitigation; the others are Extended. The mitigation is meant to improve the trade-off in the research question: keep the gain on disturbed episodes (H2a) and reduce the loss on the original task (H2b). The comparison below uses the three criteria in milestones 0.5b: implementation cost in the upstream code, hyperparameter count, and prior evidence. It adds a fourth, specific to our question: how the mitigation could conflict with learning recovery. These conflicts are hypotheses to measure, not established effects.

Upstream code: ReinFlow at `e722e15` (`third_party/ReinFlow`). Prior evidence: [m0-prior-work.md](m0-prior-work.md) (0.6, provisional classification "partially answered"); the two documents are delivered together.

## How the upstream fine-tuning loss is built

`agent/finetune/reinflow/train_ppo_flow_agent.py:429`:

```
loss = pg_loss + entropy_loss * ent_coef + v_loss * vf_coef + bc_loss * bc_coeff
```

- `actor_ft` is the policy being fine-tuned; `actor_old` is a copy of π₀ with `requires_grad = False` (`model/flow/ft_ppo/ppoflow.py:119–123`).
- `bc_loss` (W2 type, `ppoflow.py:498–507`) is the mean squared difference between the actions of `actor_old` and `actor_ft` from the same start noise, **on the observations of the current PPO minibatch**, that is, on the states the fine-tuned policy visits during training, disturbed states included. No other regularizer type is implemented.
- The pretraining flow-matching loss exists as `ReFlow.loss` (`model/flow/reflow.py:158`).
- The actor is `FlowMLP` (`model/flow/mlp_flow.py:42`): a time embedding, an optional observation MLP and the main MLP. For our state-based Can policy there is no separate perception encoder.

## Candidates

| | **M-reg**: regularize toward π₀ (weight λ) | **M-aux**: flow-matching loss on the original demonstrations (weight β) | **M-freeze**: freeze lower layers (depth d) |
|---|---|---|---|
| **Upstream change** | None: configuration only (`use_bc_loss`, `bc_loss_type: W2`, `bc_coeff`). A variant restricted to nominal episodes needs a per-sample episode-type flag carried through the rollout buffer into the loss | A demonstration loader, a call to `ReFlow.loss` on `actor_ft`'s velocity network, and one weighted term added to the loss at line 429. Estimate: 60–100 lines in our wrapper | Set `requires_grad = False` on the chosen modules of `actor_ft` before the optimizer is built. Estimate: about 10 lines |
| **Compute per update** | Two extra full denoising chains per minibatch (π₀ and the fine-tuned policy), one with gradients | One flow-matching pass per demonstration batch (a single network evaluation, no chain) | Lower than M-none |
| **Hyperparameters** | 1 (λ) | 1 (β); the demonstration batch size is fixed to the PPO minibatch size | 1 (d) |
| **Extra data** | None | The original demonstrations: one batch per PPO minibatch, so the number of demonstration samples seen grows with the number of updates. Recorded per run, because H2 compares it with M-none, which sees none (see Fairness below) | None |
| **Where it acts** | On every visited state, **disturbed states included** | Only on demonstration states, which are nominal | On all states, through reduced capacity |
| **Potential conflict with recovery (to measure)** | Direct: on a disturbed state the term pulls the action toward what π₀ does there, which is the behavior the fine-tuning is meant to change. How much this limits recovery depends on λ and is not established. The nominal-only variant removes the direct pull, at the cost of the code change above | Indirect: the term is computed on demonstration states only, but nominal and disturbed states can overlap (for example, after a regrasp) and all states share the network's weights, so it can still hold back recovery | Indirect: fewer trainable parameters for learning recovery |
| **Prior evidence** | Implemented in ReinFlow itself; DICE-RL uses selective behavior regularization with a frozen prior and residual, and describes RL from a prior as amplifying behavior already in its support. Its effect on behavior outside π₀'s support is the open concern | **Closest:** RL-Co runs ReinFlow on π₀.₅ with a supervised loss on demonstrations, stated as a way to limit forgetting, and its ablation shows real-world success depends on that term (§5.3.2). Wołczyk et al. compare behavioral cloning with other forgetting mitigations in RL fine-tuning (downstream transfer, not the original task) | Selective layer tuning on a large diffusion navigation model (L021); no manipulation or retention evidence. Our policy is a small MLP with no perception encoder, so the analogy is weak |

Not candidates for the Core mitigation:

- **Disturbance curriculum**: the adaptive curriculum in the adversarial fine-tuning paper reduced nominal loss, but in our requirements a curriculum is a training option of every disturbed variant (FR-RL-03), not a mitigation (FR-RL-04). It stays a training option, selected on validation data like the other settings.
- **Frozen π₀ plus a residual policy** (ResiP, Policy Decorator, ReCoVLA): it protects π₀'s weights instead of updating them, so it answers a different design question than our RQ, which is about fine-tuning the base policy. It is the natural reference point for retention: π₀'s weights are kept, but the combined system can still lose nominal success through the residual. Adding it would be a new Extended baseline and a requirements change, with a new actor network and changes to how the upstream code samples actions (estimate 150–300 lines). Proposed for the project lead to consider after M1, not at M0.

## Recommendation

**M-aux as the Core mitigation.**

1. **It fits the question.** It anchors the policy on the original task's states and adds no direct term on disturbed states. M-reg, as implemented upstream, also applies its pull on disturbed states; a weak H2a result with M-reg would then be hard to separate from that pull. Both remain hypotheses to measure.
2. **Its prior evidence is closest to our setup**: the same fine-tuning algorithm on a flow policy, with the same kind of anchor.
3. **One hyperparameter**, and the data already exists: the demonstrations used for π₀'s pretraining (`ARTIFACTS.md`).
4. **The cost is moderate and contained**: one loss term in our wrapper and a reused upstream loss function.

**Alternative, if the project lead prefers the least code:** M-reg restricted to nominal episodes. It has no upstream code beyond the episode flag, but it doubles the action sampling cost per update, and the unrestricted upstream version should not be used for the reason above.

**Risks to record:**

- RL's Razor reports that RL fine-tuning forgets less than supervised fine-tuning, including in a robot setting. If M-none already keeps most nominal success, H2b may show only a small effect. That is still a valid result. M1 trains on nominal episodes only (E1), so it cannot show this; the earliest valid measurement of disturbed M-none's nominal loss is M2 item 2.9c, on validation data, before the design lock.
- β trades nominal retention against recovery. It is selected on validation data only (FR-RL-05).
- M-aux's code is checked with a unit test: with β = 0 the loss equals M-none's, and with a fixed batch the added term equals `ReFlow.loss` on the demonstrations.

## Fairness under H2

H2 compares the chosen mitigation with M-none under the same disturbed training (same mix sampler, curriculum, environment-step budget and seeds), with all settings selected on validation data only (FR-RL-05). M-aux differs in two ways that the report states with the result:

- **Data:** it sees the original demonstrations in addition to the rollouts. Each run records the number of demonstration samples used. A nominal gain may come partly from that extra exposure. The Extended baseline FR-BASE-02 (extra imitation) is an additional comparison that may inform this, not a control that isolates it: its training procedure differs from joint RL training with M-aux.
- **Compute:** each update adds one forward and backward pass on a demonstration batch. Each run records wall-clock time per update, so the cost appears with the result; the budget is set in environment steps, as for M-none.

## Decision

2026-12-07: the project lead chose **M-aux** as the Core mitigation, for the reasons under Recommendation. M-reg (with or without the nominal-only restriction) and M-freeze are Extended (E3b). β and every other setting are selected on validation data only (FR-RL-05); the fairness records above are part of each M-aux run. A frozen-base residual baseline is not in scope; adding it would be a separate scope decision.
