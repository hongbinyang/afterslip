"""Checkpoint intervals and names (milestone 1.3)."""

from pathlib import Path

import pytest

from afterslip import checkpoints as ck

# An iteration of 300 chunks x 10 environments x 4 actions (the 0.7 pilot's size).
ITERATION = 12_000


def test_one_iteration_of_the_finetuning_config_is_12000_env_steps():
    assert ck.env_steps_per_iteration(300, 10, 4) == ITERATION
    assert ck.env_steps_per_iteration(1, 1, 1) == 1


@pytest.mark.parametrize("args", [(0, 10, 4), (300, -1, 4), (300, 10, 0), (300.0, 10, 4)])
def test_iteration_size_rejects_non_positive_or_non_integer_arguments(args):
    with pytest.raises(ValueError):
        ck.env_steps_per_iteration(*args)


@pytest.mark.parametrize("interval", [ITERATION, 2 * ITERATION, 100 * ITERATION])
def test_whole_multiples_of_the_iteration_are_valid_intervals(interval):
    assert ck.check_interval(interval, ITERATION) == interval


@pytest.mark.parametrize("interval", [0, -ITERATION, 10_000, ITERATION + 1, 30_000])
def test_other_intervals_are_rejected_not_shifted(interval):
    with pytest.raises(ValueError):
        ck.check_interval(interval, ITERATION)


def test_the_error_tells_the_user_what_would_be_valid():
    with pytest.raises(ValueError) as error:
        ck.check_interval(30_000, ITERATION)
    message = str(error.value)
    for number in ("30000", "12000", "24000", "36000"):
        assert number in message.replace(",", "").replace("_", "")


def test_checkpoints_are_due_exactly_on_boundaries():
    interval = 2 * ITERATION
    due = [s for s in range(ITERATION, 7 * ITERATION, ITERATION) if ck.is_boundary(s, interval)]
    assert due == [24_000, 48_000, 72_000]
    assert not ck.is_boundary(0, interval)  # nothing trained yet: nothing to save


def test_names_are_zero_padded_so_they_sort_in_step_order():
    assert ck.checkpoint_name(12_000) == "step_000012000.pt"
    assert ck.checkpoint_name(36_000, final=True) == "final_step_000036000.pt"
    steps = [120_000, 12_000, 1_200_000, 24_000]
    names = sorted(ck.checkpoint_name(s) for s in steps)
    assert [ck.parse_checkpoint_name(n)[0] for n in names] == sorted(steps)


@pytest.mark.parametrize("steps", [-1, 10**ck.STEP_DIGITS])
def test_names_reject_steps_that_cannot_sort_correctly(steps):
    with pytest.raises(ValueError):
        ck.checkpoint_name(steps)


@pytest.mark.parametrize("steps", [0, 12_000, 10**ck.STEP_DIGITS - 1])
@pytest.mark.parametrize("final", [False, True])
def test_parsing_inverts_naming(steps, final):
    name = ck.checkpoint_name(steps, final=final)
    assert ck.parse_checkpoint_name(name) == (steps, final)
    assert ck.parse_checkpoint_name(Path("/runs/x/checkpoints") / name) == (steps, final)


@pytest.mark.parametrize(
    "name", ["last.pt", "state_100.pt", "step_12000.pt", "step_000012000.pth", "xstep_000012000.pt"]
)
def test_parsing_rejects_other_files(name):
    with pytest.raises(ValueError):
        ck.parse_checkpoint_name(name)
