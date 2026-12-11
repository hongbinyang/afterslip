"""The flow network the nominal evaluator runs, from any supported checkpoint (milestone 1.7).

FR-EVAL-07: evaluation runs standalone on any checkpoint. The evaluator
(afterslip.evaluation.nominal) builds upstream's ReFlow from the pretraining config; its only
weights are `network.<k>`, one FlowMLP. Two kinds of checkpoint hold such a network:

    kind          file                                   network weights used
    pretraining   <pretraining run>/checkpoint/last.pt   state["ema"]: {"network.<k>": tensor}
    finetuning    <run>/checkpoints/step_*.pt, final_*   state["model"]["actor_ft.policy.<k>"]

A fine-tuning checkpoint (afterslip/checkpoints.py) is {"format": 1, "model": ..., ...,
"compatibility": ...}. Its "model" holds the whole PPO agent:
    actor_ft.policy.<k>            the fine-tuned FlowMLP: the policy being evaluated
    actor_ft.explore_noise_net.<k> exploration noise, used in training only
    actor_old.<k>                  the frozen base policy (pi_0)
    critic.<k>                     the value network
Fine-tuning has no EMA: it starts from pi_0's EMA weights and tunes actor_ft.policy directly.
Upstream's evaluation action for it (PPOFlow.get_actions(eval_mode=True)) is one flow step
with actor_ft.policy's velocity and no exploration noise, which is ReFlow.sample with that
network: so one evaluator runs both kinds.

    checkpoint_kind(state)          "pretraining" or "finetuning", from the keys
    finetuned_network(model)        actor_ft.policy.<k> -> network.<k>
    network_weights(state)          (weights for ReFlow.load_state_dict, label of what they are)
    check_network_config(state, c)  a fine-tuned network must have the evaluator's architecture
    check_normalization(state, h)   a fine-tuned network must be fed its own normalization file
    training_progress(state)        how far training had got, for the evaluation record
    resolve_checkpoint(path)        the file to evaluate: a checkpoint, or a run's latest
    finetuning_run(checkpoint, ...) the fine-tuning run a checkpoint file probably came from
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from afterslip import checkpoints

PRETRAINING = "pretraining"
FINETUNING = "finetuning"
FINETUNED_PREFIX = "actor_ft.policy."
NETWORK_PREFIX = "network."
# The fine-tuning checkpoint layout this code reads (afterslip/checkpoints.py).
FINETUNING_FORMAT = checkpoints.FORMAT


def checkpoint_kind(state: dict[str, Any]) -> str:
    """PRETRAINING if the checkpoint has EMA weights ("ema"), FINETUNING if it is one of our
    fine-tuning checkpoints ("format" and "model"); ValueError otherwise.

    A fine-tuning checkpoint whose "format" is not FINETUNING_FORMAT is refused with a
    message naming both formats: its layout may differ, so nothing in it can be trusted.
    """
    # Decided from the keys only, never guessed: upstream's own fine-tuning checkpoints
    # ({"itr", "model", ...}) have neither "ema" nor "format", so they are refused.
    if "ema" in state:
        return PRETRAINING
    if "format" in state and "model" in state:
        if state["format"] != FINETUNING_FORMAT:
            raise ValueError(
                f"fine-tuning checkpoint format {state['format']!r}; "
                f"this code reads format {FINETUNING_FORMAT}"
            )
        return FINETUNING
    raise ValueError(f"unknown checkpoint layout (keys: {sorted(state)})")


def finetuned_network(model: dict[str, Any]) -> dict[str, Any]:
    """The fine-tuned FlowMLP's weights from a fine-tuning checkpoint's "model", renamed for
    the evaluator's ReFlow: "actor_ft.policy.<k>" -> "network.<k>". All other entries
    (exploration noise, pi_0, critic) are left out. ValueError if there are none.
    """
    # The prefix keeps its trailing dot, so "actor_ft.policy_extra.<k>" cannot match. Sliced,
    # not str.removeprefix, which needs Python 3.9.
    result = {}
    for key, value in model.items():
        if key.startswith(FINETUNED_PREFIX):
            result[NETWORK_PREFIX + key[len(FINETUNED_PREFIX) :]] = value
    if not result:
        raise ValueError(
            f"no fine-tuned network in the checkpoint: no key starts with {FINETUNED_PREFIX!r}"
        )
    return result


def network_weights(state: dict[str, Any]) -> tuple[dict[str, Any], str]:
    """(weights for ReFlow.load_state_dict(..., strict=True), what they are).

    pretraining -> (state["ema"], "ema")
    finetuning  -> (finetuned_network(state["model"]), "actor_ft.policy")
    The label goes into the evaluation record ("weights").
    """
    if checkpoint_kind(state) == PRETRAINING:
        return state["ema"], "ema"
    return finetuned_network(state["model"]), "actor_ft.policy"


def check_network_config(state: dict[str, Any], network_cfg: dict[str, Any]) -> None:
    """Raise ValueError unless a fine-tuned network has the evaluator's architecture.

    network_cfg: the evaluator's network config as a plain dict (its cfg.model.network,
    resolved). A fine-tuning checkpoint records the fine-tuned network's config as
    state["compatibility"]["model"]["policy"]; the two must be equal. Name every entry that
    differs. A pretraining checkpoint has no such record: strict loading checks it instead,
    so nothing to do here.
    """
    # A strict load compares names and shapes only. A setting without weights, such as
    # activation_type, would load cleanly and silently run a different function.
    if checkpoint_kind(state) != FINETUNING:
        return
    saved = state["compatibility"]["model"]["policy"]
    differences = [
        f"{key}: checkpoint {saved.get(key)!r}, evaluator {network_cfg.get(key)!r}"
        for key in sorted(set(saved) | set(network_cfg))
        if saved.get(key) != network_cfg.get(key)
    ]
    if differences:
        raise ValueError(
            "the fine-tuned network's architecture differs from the evaluator's: "
            + "; ".join(differences)
        )


def check_normalization(state: dict[str, Any], actual_sha256: str) -> str | None:
    """The normalization sha256 a fine-tuning checkpoint records, after checking that the file
    the evaluator loads (sha256 `actual_sha256`) is that file; ValueError naming both hashes
    if not.

    A pretraining checkpoint records none: return None. Its expected hash comes from its run
    or the policy selection, and nominal.check_provenance checks that one.
    """
    if checkpoint_kind(state) != FINETUNING:
        return None
    recorded: str = state["compatibility"]["normalization_sha256"]
    if actual_sha256 != recorded:
        raise ValueError(
            f"normalization file has sha256 {actual_sha256}, but the checkpoint was trained "
            f"with {recorded}; its actions would be scaled wrongly"
        )
    return recorded


def training_progress(state: dict[str, Any]) -> dict[str, Any]:
    """How far training had got when the checkpoint was written, for the evaluation record.

    pretraining -> {"epoch": ...}
    finetuning  -> {"completed_iterations": ..., "env_steps": ..., "final": ...,
                    "base_policy_sha256": ...}
    Plain values only (they go into JSON).
    """
    if checkpoint_kind(state) == PRETRAINING:
        return {"epoch": int(state["epoch"])}
    return {
        "completed_iterations": int(state["completed_iterations"]),
        "env_steps": int(state["env_steps"]),
        "final": bool(state["final"]),
        "base_policy_sha256": state["compatibility"]["base_policy_sha256"],
    }


def resolve_checkpoint(path: Path) -> Path:
    """The checkpoint file to evaluate for --checkpoint `path`.

    A file: itself (its kind is decided when it is loaded). A fine-tuning run folder (it has
    a checkpoints/ folder): its latest complete checkpoint, as a resume picks it
    (checkpoints.latest_checkpoint). Anything else: FileNotFoundError saying what was expected.
    """
    path = Path(path)
    if path.is_file():
        return path
    if (path / "checkpoints").is_dir():
        return checkpoints.latest_checkpoint(path / "checkpoints")
    raise FileNotFoundError(
        f"{path} is neither a checkpoint file nor a fine-tuning run folder "
        "(a folder with checkpoints/ inside)"
    )


def finetuning_run(
    checkpoint: Path, base_policy_sha256: str, normalization_sha256: str
) -> tuple[Path | None, str]:
    """(the fine-tuning run `checkpoint` is inferred to come from, or None; how).

    A checkpoint file does not name its run, and a copied or renamed file can sit anywhere.
    So a source run is inferred only when the file is where fine-tuning writes it,
    <run>/checkpoints/<step_*.pt or final_step_*.pt>, and that run's manifest.json records
    the same base policy and normalization file (sha256) as the checkpoint itself. Otherwise
    the source run is unknown: None, with the reason. Either way the checkpoint's own path and
    sha256 identify what was evaluated.

    An inference from location and matching inputs, never a verified source: two runs can
    share both input hashes, so a file put into another run's checkpoints/ folder cannot be
    told apart from that run's own checkpoints.
    """
    checkpoint = Path(checkpoint)
    run = checkpoint.parent.parent
    try:
        checkpoints.parse_checkpoint_name(checkpoint)
    except ValueError:
        return None, "unknown: not a file name fine-tuning writes"
    if checkpoint.parent.name != "checkpoints":
        return None, "unknown: not inside a run's checkpoints/ folder"
    manifest_path = run / "manifest.json"
    try:
        inputs = json.loads(manifest_path.read_text())["inputs"]
    except (OSError, ValueError, KeyError, TypeError):
        return None, f"unknown: no readable run record ({manifest_path})"
    expected = {"base_policy": base_policy_sha256, "normalization": normalization_sha256}
    for name, sha in expected.items():
        entry = inputs.get(name) if isinstance(inputs, dict) else None
        if not isinstance(entry, dict) or entry.get("sha256") != sha:
            return None, f"unknown: {manifest_path} records another {name} file"
    return run, (
        "inferred, not verified: the file is in the run's checkpoints/ folder and the run's "
        "manifest.json records the same base policy and normalization file"
    )
