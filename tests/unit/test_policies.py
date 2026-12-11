"""Which network the evaluator runs, from either kind of checkpoint (milestone 1.7)."""

from __future__ import annotations

import json
import shutil

import pytest
import torch

from afterslip import checkpoints as ck
from afterslip.evaluation import policies

NETWORK_CFG = {
    "_target_": "model.flow.mlp_flow.FlowMLP",
    "horizon_steps": 4,
    "action_dim": 7,
    "cond_dim": 23,
    "time_dim": 32,
    "mlp_dims": [512, 512, 512],
    "activation_type": "ReLU",
    "out_activation_type": "Identity",
    "use_layernorm": False,
    "residual_style": True,
}


NORM_SHA = "1" * 64
BASE_SHA = "2" * 64


def _pretraining():
    weights = {"network.mlp.0.weight": torch.ones(2), "network.time.bias": torch.zeros(1)}
    return {"epoch": 3, "model": {"network.mlp.0.weight": torch.full((2,), 9.0)}, "ema": weights}


def _finetuning(**change):
    model = {
        "actor_ft.policy.mlp.0.weight": torch.ones(2),
        "actor_ft.policy.time.bias": torch.zeros(1),
        "actor_ft.explore_noise_net.mlp_logvar.0.weight": torch.ones(3),
        "actor_old.mlp.0.weight": torch.full((2,), 5.0),
        "critic.Q1.0.weight": torch.ones(4),
    }
    state = {
        "format": ck.FORMAT,
        "final": False,
        "completed_iterations": 10,
        "env_steps": 120000,
        "model": model,
        "compatibility": {
            "model": {"policy": dict(NETWORK_CFG)},
            "base_policy_sha256": BASE_SHA,
            "normalization_sha256": NORM_SHA,
        },
    }
    state.update(change)
    return state


# --- checkpoint_kind ---------------------------------------------------------------------


def test_the_kind_is_read_from_the_keys():
    assert policies.checkpoint_kind(_pretraining()) == policies.PRETRAINING
    assert policies.checkpoint_kind(_finetuning()) == policies.FINETUNING


@pytest.mark.parametrize(
    "state",
    [
        {"itr": 4, "model": {}},  # upstream's own fine-tuning checkpoint (last.pt)
        {"weights": {}},
        {},
    ],
)
def test_unknown_layouts_are_refused(state):
    with pytest.raises(ValueError):
        policies.checkpoint_kind(state)


def test_another_checkpoint_format_is_refused_by_name():
    with pytest.raises(ValueError, match=str(ck.FORMAT + 1)):
        policies.checkpoint_kind(_finetuning(format=ck.FORMAT + 1))


# --- finetuned_network -------------------------------------------------------------------


def test_only_the_fine_tuned_network_is_kept_and_renamed():
    weights = policies.finetuned_network(_finetuning()["model"])
    assert set(weights) == {"network.mlp.0.weight", "network.time.bias"}
    assert torch.equal(weights["network.mlp.0.weight"], torch.ones(2))


def test_a_similar_prefix_is_not_the_network():
    model = {"actor_ft.policy_extra.w": torch.ones(1), "actor_ft.policy.w": torch.ones(1)}
    assert set(policies.finetuned_network(model)) == {"network.w"}


def test_a_model_without_a_fine_tuned_network_is_refused():
    with pytest.raises(ValueError):
        policies.finetuned_network({"actor_old.w": torch.ones(1)})


# --- network_weights ---------------------------------------------------------------------


def test_pretraining_checkpoints_give_their_ema_weights():
    state = _pretraining()
    weights, label = policies.network_weights(state)
    assert label == "ema" and weights is state["ema"]


def test_fine_tuning_checkpoints_give_the_fine_tuned_actor():
    weights, label = policies.network_weights(_finetuning())
    assert label == "actor_ft.policy"
    assert set(weights) == {"network.mlp.0.weight", "network.time.bias"}


# --- check_network_config ----------------------------------------------------------------


def test_the_same_architecture_passes():
    policies.check_network_config(_finetuning(), dict(NETWORK_CFG))
    policies.check_network_config(_pretraining(), dict(NETWORK_CFG))  # nothing to compare


def test_every_architecture_difference_is_named():
    current = {**NETWORK_CFG, "activation_type": "Mish", "mlp_dims": [256, 256]}
    with pytest.raises(ValueError) as error:
        policies.check_network_config(_finetuning(), current)
    assert "activation_type" in str(error.value) and "mlp_dims" in str(error.value)
    assert "time_dim" not in str(error.value)


# --- check_normalization -----------------------------------------------------------------


def test_a_fine_tuned_network_gets_its_recorded_normalization():
    assert policies.check_normalization(_finetuning(), NORM_SHA) == NORM_SHA


def test_another_normalization_file_is_refused_naming_both_hashes():
    with pytest.raises(ValueError) as error:
        policies.check_normalization(_finetuning(), "3" * 64)
    assert NORM_SHA in str(error.value) and "3" * 64 in str(error.value)


def test_a_pretraining_checkpoint_records_no_normalization():
    assert policies.check_normalization(_pretraining(), "3" * 64) is None


# --- training_progress -------------------------------------------------------------------


def test_a_fine_tuning_checkpoint_reports_its_env_steps_and_base_policy():
    assert policies.training_progress(_finetuning()) == {
        "completed_iterations": 10,
        "env_steps": 120000,
        "final": False,
        "base_policy_sha256": BASE_SHA,
    }


def test_a_pretraining_checkpoint_reports_its_epoch():
    assert policies.training_progress(_pretraining()) == {"epoch": 3}


# --- resolve_checkpoint ------------------------------------------------------------------


def test_a_checkpoint_file_is_evaluated_as_given(tmp_path):
    path = tmp_path / "anything.pt"
    path.write_bytes(b"")
    assert policies.resolve_checkpoint(path) == path


def test_a_fine_tuning_run_folder_means_its_latest_complete_checkpoint(tmp_path):
    folder = tmp_path / "run" / "checkpoints"
    folder.mkdir(parents=True)
    for name in ("step_000000040.pt", "step_000000080.pt", "step_000000120.pt.tmp"):
        (folder / name).write_bytes(b"")
    assert policies.resolve_checkpoint(tmp_path / "run") == folder / "step_000000080.pt"


def test_a_folder_without_checkpoints_is_refused(tmp_path):
    with pytest.raises(FileNotFoundError, match="neither a checkpoint file"):
        policies.resolve_checkpoint(tmp_path)
    (tmp_path / "checkpoints").mkdir()
    with pytest.raises(FileNotFoundError):  # a run folder with no complete checkpoint yet
        policies.resolve_checkpoint(tmp_path)


# --- finetuning_run --------------------------------------------------------------------

BASE, NORM = "b" * 64, "n" * 64


def _run(tmp_path, base=BASE, norm=NORM):
    """A fine-tuning run folder with one checkpoint, as fine-tuning lays it out."""
    run = tmp_path / "run"
    (run / "checkpoints").mkdir(parents=True)
    checkpoint = run / "checkpoints" / "step_000000040.pt"
    checkpoint.write_bytes(b"")
    inputs = {"base_policy": {"sha256": base}, "normalization": {"sha256": norm}}
    (run / "manifest.json").write_text(json.dumps({"inputs": inputs}))
    return run, checkpoint


def test_a_checkpoint_in_its_run_names_the_run(tmp_path):
    run, checkpoint = _run(tmp_path)
    found, check = policies.finetuning_run(checkpoint, BASE, NORM)
    assert found == run and check.startswith("inferred, not verified")


def test_a_copied_checkpoint_has_no_known_run(tmp_path):
    _, checkpoint = _run(tmp_path)
    for copy in (tmp_path / "step_000000040.pt", tmp_path / "x" / "checkpoints" / "best.pt"):
        copy.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(checkpoint, copy)
        found, check = policies.finetuning_run(copy, BASE, NORM)
        assert found is None and check.startswith("unknown:")


def test_a_run_without_a_record_or_with_other_inputs_is_unknown(tmp_path):
    run, checkpoint = _run(tmp_path, base="c" * 64)
    found, check = policies.finetuning_run(checkpoint, BASE, NORM)
    assert found is None and "another base_policy file" in check
    (run / "manifest.json").unlink()
    found, check = policies.finetuning_run(checkpoint, BASE, NORM)
    assert found is None and "no readable run record" in check
