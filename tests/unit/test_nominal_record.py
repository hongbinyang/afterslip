"""The evaluation record of a fine-tuning checkpoint (milestone 1.7)."""

from __future__ import annotations

import json
from types import SimpleNamespace

from afterslip.evaluation import nominal


def _policy():
    return SimpleNamespace(
        kind="finetuning",
        weights="actor_ft.policy",
        progress={"completed_iterations": 10, "env_steps": 120000, "base_policy_sha256": "b" * 64},
        cfg=SimpleNamespace(normalization_path="/data/normalization.npz"),
        normalization_sha256="1" * 64,
        recorded_normalization_sha256="1" * 64,
    )


def test_the_record_names_the_checkpoint_its_run_and_what_was_checked(tmp_path):
    run = tmp_path / "ft"
    (run / "checkpoints").mkdir(parents=True)
    checkpoint = run / "checkpoints" / "step_000120000.pt"
    inputs = {"base_policy": {"sha256": "b" * 64}, "normalization": {"sha256": "1" * 64}}
    (run / "manifest.json").write_text(json.dumps({"inputs": inputs}))
    settings = nominal.finetuned_settings(_policy(), checkpoint, "a" * 64)
    assert settings == {
        "protocol": "docs/m0-evaluation-protocol.md",
        "checkpoint_kind": "finetuning",
        "finetuning_run": str(run),
        "finetuning_run_check": (
            "inferred, not verified: the file is in the run's checkpoints/ folder and the "
            "run's manifest.json records the same base policy and normalization file"
        ),
        "checkpoint": str(checkpoint),
        "checkpoint_sha256": "a" * 64,
        "training_progress": _policy().progress,
        "weights": "actor_ft.policy",
        "normalization": "/data/normalization.npz",
        "normalization_sha256": "1" * 64,
        "normalization_expected_sha256": "1" * 64,
        "normalization_provenance": "recorded by the fine-tuning checkpoint",
    }
    json.dumps(settings)  # it goes into manifest.json and summary.json


def test_a_checkpoint_outside_a_run_folder_has_no_inferred_run(tmp_path):
    checkpoint = tmp_path / "copied.pt"  # a copied or renamed file: its source run is unknown
    settings = nominal.finetuned_settings(_policy(), checkpoint, "a" * 64)
    assert settings["finetuning_run"] is None
    assert settings["finetuning_run_check"].startswith("unknown:")
    assert (settings["checkpoint"], settings["checkpoint_sha256"]) == (str(checkpoint), "a" * 64)
