"""The training environment equals the evaluation environment (milestone 0.7; M1 1.1).

Fine-tuning runs in upstream ReinFlow's Can environment (robomimic env_meta `can.json`
plus the `robomimic_lowdim` and `multi_step` wrappers); evaluation runs in our
RobosuiteCanTask with the M0 protocol's mappings (afterslip.evaluation.nominal.Policy). A
policy improved in one must be judged in the same task, so this checks, with fixture seeds
only: controller settings, observation order and normalization, action mapping, step-by-step
dynamics, the success signal and the horizon. A difference fails with the values, so it is
reported, not hidden. Two known differences are asserted explicitly, with why they have no
effect: the damping-ratio limit (unused with fixed impedance) and the observation dtype
(float32 at the policy input in both).
"""

from __future__ import annotations

import h5py
import numpy as np
import pytest
from omegaconf import OmegaConf

from afterslip.data import can_demos
from afterslip.tasks.robosuite_can import CanTaskConfig, RobosuiteCanTask
from afterslip.upstream import REINFLOW_DIR, configure_reinflow

pytestmark = pytest.mark.integration

ENV_META = REINFLOW_DIR / "cfg" / "robomimic" / "env_meta" / "can.json"
FINETUNE = REINFLOW_DIR.parents[1] / "configs" / "finetune" / "can_ppo_reflow_mlp_state.yaml"
STATS = can_demos.DEFAULT_OUT_DIR / "normalization.npz"
SEEDS = (0, 1, 2, 3, 4)  # fixture seeds
HORIZON = CanTaskConfig.horizon
EXACT_STEPS = 20  # identical at every step before contact effects can appear
DRIFT_BOUND = 5e-3  # normalized units; measured worst 1.5e-3 (see the trajectory test)


@pytest.fixture(scope="module")
def stats():
    if not STATS.is_file():
        pytest.skip("data not prepared; run `make data-can`")
    return np.load(STATS)


@pytest.fixture(scope="module")
def finetune_cfg():
    return OmegaConf.load(FINETUNE)


@pytest.fixture
def upstream_env(stats, finetune_cfg):
    """Upstream's Can environment as fine-tuning builds it, one action per step."""
    configure_reinflow()
    from env.gym_utils import make_async

    wrappers = OmegaConf.create(
        {
            "robomimic_lowdim": {
                "normalization_path": str(STATS),
                "low_dim_keys": list(finetune_cfg.env.wrappers.robomimic_lowdim.low_dim_keys),
            },
            "multi_step": {
                "n_obs_steps": 1,
                "n_action_steps": 1,
                "max_episode_steps": finetune_cfg.env.max_episode_steps,
                "reset_within_step": False,
            },
        }
    )
    env = make_async(
        "can",
        num_envs=1,
        asynchronous=False,
        wrappers=wrappers,
        robomimic_env_cfg_path=str(ENV_META),
        obs_dim=finetune_cfg.obs_dim,
        action_dim=finetune_cfg.action_dim,
        max_episode_steps=finetune_cfg.env.max_episode_steps,
    )
    yield env
    env.close()


def _robosuite(upstream_env):
    """The robosuite environment inside upstream's wrappers."""
    return upstream_env.envs[0].env.env.env


def _normalized_obs(raw: dict, stats) -> np.ndarray:
    """The evaluation's observation mapping (afterslip.evaluation.nominal.Policy.chunk).

    The policy network takes float32: the evaluation casts this float64 vector to float32,
    and upstream's vector env stores it as float32, so float32 values are compared, exactly.
    """
    state = can_demos.observation_vector(raw)
    normalized = 2 * (
        (state - stats["obs_min"]) / (stats["obs_max"] - stats["obs_min"] + 1e-6) - 0.5
    )
    return normalized.astype(np.float32)


def _env_action(normalized: np.ndarray, stats) -> np.ndarray:
    """The evaluation's action mapping (Policy.chunk, after clipping to [-1, 1])."""
    return (normalized + 1) / 2 * (stats["action_max"] - stats["action_min"]) + stats["action_min"]


def test_controller_and_task_settings_match(upstream_env, finetune_cfg):
    # Compare the controllers as instantiated, not the config dicts: upstream's can.json
    # names the damping `damping` (older robosuite), which robosuite 1.4.1 does not read; its
    # OSC_POSE then uses its default damping_ratio 1, the same value as ours.
    import json

    task = RobosuiteCanTask(CanTaskConfig())
    task.reset(seed=0)
    upstream_env.seed([0])
    upstream_env.reset()
    ours = vars(task.benchmark_env.robots[0].controller)
    theirs = vars(_robosuite(upstream_env).robots[0].controller)
    settings = [k for k, v in ours.items() if isinstance(v, (np.ndarray, float, int, bool, str))]
    differences = {
        k: (ours[k], theirs.get(k)) for k in settings if not np.array_equal(ours[k], theirs.get(k))
    }
    # Known, without effect: can.json's `damping_limits` is also not read, so upstream keeps
    # robosuite's default damping-ratio limit (100) where ours has 10. Limits are used only
    # with variable impedance; both controllers use fixed impedance.
    assert ours["impedance_mode"] == theirs["impedance_mode"] == "fixed"
    inert = differences.pop("damping_ratio_max", None)
    assert inert is not None and inert[0].max() == 10 and inert[1].max() == 100
    assert differences == {}, f"controllers differ (ours, upstream): {differences}"
    assert type(task.benchmark_env.robots[0].controller) is type(
        _robosuite(upstream_env).robots[0].controller
    )
    meta = json.loads(ENV_META.read_text())
    assert meta["env_name"] == CanTaskConfig.env_name
    assert meta["env_kwargs"]["robots"] == [CanTaskConfig.robot]
    assert meta["env_kwargs"]["control_freq"] == CanTaskConfig.control_freq_hz
    assert meta["env_kwargs"]["reward_shaping"] is False  # sparse reward: 1 on success
    assert finetune_cfg.env.max_episode_steps == CanTaskConfig.horizon


def test_action_mapping_is_the_same(upstream_env, stats):
    wrapper = upstream_env.envs[0].env
    normalized = np.random.default_rng(0).uniform(-1, 1, size=(50, 7))
    np.testing.assert_array_equal(
        wrapper.unnormalize_action(normalized), _env_action(normalized, stats)
    )


@pytest.mark.parametrize("seed", SEEDS)
def test_same_seed_and_actions_give_the_same_episode(upstream_env, stats, seed):
    # Actions are float32, as the policy emits them. Both environments are deterministic
    # by themselves, but they are built by different code (robomimic's env factory vs
    # robosuite.make): right after reset MuJoCo's solver warm start already differs by
    # about 1e-11, and contacts can amplify that. Measured on fixture seeds 0-4 over 300
    # steps of random actions: four seeds identical at every step, one (seed 2) differing
    # from step 90 by at most 1.5e-3 (normalized units). The bound below allows for that
    # and fails on any real difference in settings or mappings, which shows at reset or
    # within the first steps.
    task = RobosuiteCanTask(CanTaskConfig())
    upstream_env.seed([seed])
    theirs = upstream_env.reset()["state"][0, -1]
    ours = _normalized_obs(task.reset(seed=seed), stats)
    np.testing.assert_array_equal(ours, theirs, err_msg=f"reset, seed {seed}")

    actions = np.random.default_rng(seed).uniform(-1, 1, size=(HORIZON, 7)).astype(np.float32)
    worst, ours_end, theirs_end = 0.0, None, None
    for t, action in enumerate(actions, 1):
        obs, reward, terminated, truncated, _info = upstream_env.step(action[None, None])
        result = task.step(_env_action(action, stats))
        worst = max(
            worst,
            float(np.abs(_normalized_obs(result.observation, stats) - obs["state"][0, -1]).max()),
        )
        if t <= EXACT_STEPS:
            assert worst == 0.0, f"seed {seed}: differs at step {t}, before any contact"
        if theirs_end is None and (terminated[0] or truncated[0]):
            theirs_end = (t, bool(reward[0] == 1))
        if ours_end is None and (result.success or result.timeout):
            ours_end = (t, result.success)
        if ours_end and theirs_end:
            break
    assert worst <= DRIFT_BOUND, f"seed {seed}: observations drift by {worst:.2e}"
    assert ours_end == theirs_end, f"seed {seed}: episode ends differ (ours, upstream)"


def test_success_is_signalled_the_same_way(upstream_env, stats):
    # The final state of a demonstration is a success state for both environments.
    raw = can_demos.DEFAULT_RAW_DIR / "can_ph_low_dim_v15.hdf5"
    with h5py.File(raw, "r") as f:
        final_state = f["data/demo_0/states"][-1]
    task = RobosuiteCanTask(CanTaskConfig())
    task.reset(seed=0)
    upstream_env.seed([0])
    upstream_env.reset()
    for sim in (task.benchmark_env.sim, _robosuite(upstream_env).sim):
        sim.set_state_from_flattened(final_state)
        sim.forward()
    hold = (0 - stats["action_min"]) / (stats["action_max"] - stats["action_min"]) * 2 - 1
    _obs, reward, terminated, truncated, _info = upstream_env.step(hold[None, None])
    result = task.step(_env_action(hold, stats))
    assert result.success is True
    assert reward[0] == 1.0 and bool(terminated[0]) is True and bool(truncated[0]) is False


def test_the_horizon_ends_both_episodes_at_the_same_step(upstream_env, stats):
    task = RobosuiteCanTask(CanTaskConfig())
    task.reset(seed=0)
    upstream_env.seed([0])
    upstream_env.reset()
    hold = (0 - stats["action_min"]) / (stats["action_max"] - stats["action_min"]) * 2 - 1
    ours_end = theirs_end = None
    for t in range(1, CanTaskConfig.horizon + 2):
        if theirs_end is None:
            _obs, _r, terminated, truncated, _info = upstream_env.step(hold[None, None])
            if terminated[0] or truncated[0]:
                theirs_end = (t, bool(truncated[0]))
        if ours_end is None:
            result = task.step(_env_action(hold, stats))
            if result.success or result.timeout:
                ours_end = (t, bool(result.timeout))
        if ours_end and theirs_end:
            break
    assert ours_end == (CanTaskConfig.horizon, True)
    assert theirs_end == (CanTaskConfig.horizon, True)
