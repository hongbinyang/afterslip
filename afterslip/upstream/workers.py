"""Replay fixed actions in upstream's vectorized environment (milestone 1.5b, FR-ENV-06).

`env.n_envs` in the fine-tuning config is the worker count: upstream runs each environment in
its own process (AsyncVectorEnv) and steps them all together. An environment's results must
depend on its own seed and actions only, never on how many others run next to it. Replaying
the same actions from the same seeds with 1 worker and with N workers checks that
(tests/integration/test_workers.py).

The actions are fixed in advance instead of coming from the policy: a policy call on a batch
of N observations can differ in the last float bits from N calls on one, which would be a
difference in the network arithmetic, not in the environments.

Array shapes: T action chunks, act_steps actions per chunk (4), obs_dim 23, action_dim 7.
"""

from __future__ import annotations

from dataclasses import dataclass, fields
from typing import Any, Sequence

import numpy as np
from omegaconf import DictConfig

from afterslip.upstream.finetune import keep_shared_buffers_alive


@dataclass(frozen=True)
class Trace:
    """What one environment returned: the reset, then T action chunks."""

    observations: np.ndarray  # (T + 1, obs_dim); [0] is the reset, [t + 1] follows chunk t
    rewards: np.ndarray  # (T,), summed over the chunk's actions
    terminated: np.ndarray  # (T,) bool
    truncated: np.ndarray  # (T,) bool, the step limit was reached


def make_workers(cfg: DictConfig, n_envs: int) -> Any:
    """Upstream's vectorized environment with n_envs processes, built as its trainer does
    (third_party/ReinFlow/agent/finetune/reinflow/train_agent.py:76). Close it after use."""
    from env.gym_utils import make_async

    keep_shared_buffers_alive()
    return make_async(
        cfg.env.name,
        num_envs=n_envs,
        asynchronous=True,
        max_episode_steps=cfg.env.max_episode_steps,
        wrappers=cfg.env.wrappers,
        robomimic_env_cfg_path=cfg.robomimic_env_cfg_path,
        obs_dim=cfg.obs_dim,
        action_dim=cfg.action_dim,
    )


def fixed_actions(seed: int, chunks: int, act_steps: int, action_dim: int) -> np.ndarray:
    """The actions replayed for one seed, uniform in [-1, 1]: (chunks, act_steps, action_dim).

    Drawn from a generator of their own; NumPy's global one places the objects.
    """
    rng = np.random.default_rng(seed)
    return rng.uniform(-1.0, 1.0, size=(chunks, act_steps, action_dim))


def replay(venv: Any, seeds: Sequence[int], actions: np.ndarray) -> list[Trace]:
    """Seed environment i with seeds[i], reset all, execute actions[i]; one Trace per seed.

    venv:    a vectorized environment with len(seeds) workers (make_workers)
    actions: (len(seeds), T, act_steps, action_dim)

    When an episode ends inside the replay, upstream resets that environment at once, so the
    observation after that chunk is already the next episode's reset.
    """
    if len(seeds) != len(actions):
        raise ValueError(f"{len(seeds)} seeds for the actions of {len(actions)} environments")
    venv.seed(list(seeds))
    first = venv.reset_arg([{} for _ in seeds])
    observations = [np.stack([obs["state"][-1] for obs in first])]
    rewards, terminated, truncated = [], [], []
    for t in range(actions.shape[1]):
        obs, reward, term, trunc, _info = venv.step(actions[:, t])
        observations.append(obs["state"][:, -1].copy())
        rewards.append(np.array(reward))
        terminated.append(np.array(term))
        truncated.append(np.array(trunc))
    return [
        Trace(
            observations=np.stack(observations)[:, i],
            rewards=np.stack(rewards)[:, i],
            terminated=np.stack(terminated)[:, i],
            truncated=np.stack(truncated)[:, i],
        )
        for i in range(len(seeds))
    ]


def differences(a: Trace, b: Trace) -> list[str]:
    """The fields in which two traces are not exactly equal, with the first differing index."""
    out = []
    for field in fields(Trace):
        x, y = getattr(a, field.name), getattr(b, field.name)
        if x.shape != y.shape:
            out.append(f"{field.name}: shapes {x.shape} and {y.shape}")
        elif not np.array_equal(x, y):
            out.append(f"{field.name}: first difference at index {np.argwhere(x != y)[0][0]}")
    return out
