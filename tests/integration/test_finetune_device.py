"""Fine-tuning runs on the chosen device and records it (milestone 1.5).

Uses the tiny checkpoint from conftest.py and one environment, like test_finetune.py.
"""

from __future__ import annotations

import copy
import json

import pytest
import torch

from afterslip.device import resolve_device
from afterslip.upstream import finetune

pytestmark = pytest.mark.integration


@pytest.fixture
def pilot(finetune_cfg, finetune_base, tmp_path):
    """Run a tiny pilot on a device: pilot(device) -> (result, manifest)."""

    def run_on(device: str) -> tuple[dict, dict]:
        out = tmp_path / device
        result = finetune.run(finetune_cfg(out, f"device={device}"), out, finetune_base, pilot=True)
        manifest = json.loads((out / "manifest.json").read_text())
        return result, manifest

    return run_on


def test_auto_runs_on_the_resolved_device_and_records_it(pilot):
    result, manifest = pilot("auto")
    assert manifest["device"] == resolve_device("auto")
    assert manifest["config"]["config"]["device"] == manifest["device"]
    assert result["iterations"][-1]["actor_updated"]


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="no MPS on this machine")
def test_a_pilot_with_actor_updates_completes_on_mps(pilot):
    # Upstream itself checks that the first PPO ratio is 1.00 (train_ppo_flow_agent.py:426),
    # so a wrong old log-probability on the device would stop this run.
    result, manifest = pilot("mps")
    assert manifest["device"] == "mps"
    assert [it["actor_updated"] for it in result["iterations"]] == [False, False, True]


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="no MPS on this machine")
def test_the_first_ppo_loss_agrees_between_cpu_and_mps(pilot, monkeypatch):
    """Same weights and minibatch give the same loss on both devices, within float32 noise.

    Whole runs are not compared: among other differences, the minibatch order comes from
    torch.randperm on the device, and the CPU and MPS random streams differ, so later
    updates can diverge.
    """
    first: dict = {}
    instrument = finetune.instrument

    def instrument_and_capture(agent, record, iterations):
        instrument(agent, record, iterations)
        loss = agent.model.loss

        def capture_then_loss(*args, **kwargs):
            if not first:  # copies taken before the loss, so nothing it changes leaks in
                first.update(
                    model=copy.deepcopy(agent.model).cpu(),
                    args=copy.deepcopy(args),
                    kwargs=dict(kwargs, verbose=False),
                )
            return loss(*args, **kwargs)

        agent.model.loss = capture_then_loss

    monkeypatch.setattr(finetune, "instrument", instrument_and_capture)
    pilot("cpu")
    assert first, "no PPO update ran"

    def to(device, value):
        if isinstance(value, (tuple, list)):
            return type(value)(to(device, v) for v in value)
        if isinstance(value, dict):
            return {k: to(device, v) for k, v in value.items()}
        return value.to(device) if torch.is_tensor(value) else value

    def loss_on(device):
        model = copy.deepcopy(first["model"]).to(device)
        for module in model.modules():  # upstream modules also keep their device as a string
            if isinstance(getattr(module, "device", None), (str, torch.device)):
                module.device = device
        torch.manual_seed(0)
        # type(model).loss: the copy also holds the capturing wrapper set on the instance.
        out = type(model).loss(model, *to(device, first["args"]), **first["kwargs"])
        return [float(x) for x in out[:3]]  # policy-gradient, entropy and value losses

    cpu, cpu_again, mps = loss_on("cpu"), loss_on("cpu"), loss_on("mps")
    assert cpu == cpu_again, "the loss is not deterministic on the CPU"
    assert mps == pytest.approx(cpu, rel=1e-4, abs=1e-6)
