"""Device choice for training and evaluation (milestone 1.5)."""

from __future__ import annotations

import pytest
import torch

from afterslip.device import resolve_device

pytestmark = pytest.mark.unit


@pytest.fixture
def machine(monkeypatch):
    """Pretend the machine has the given accelerators: machine(cuda=..., mps=..., gpus=...).

    gpus is the number of CUDA devices; it defaults to 2 when cuda is True, else 0.
    """

    def set_up(cuda: bool, mps: bool, gpus: int | None = None) -> None:
        count = (2 if cuda else 0) if gpus is None else gpus
        monkeypatch.setattr(torch.cuda, "is_available", lambda: cuda)
        monkeypatch.setattr(torch.cuda, "device_count", lambda: count)
        monkeypatch.setattr(torch.backends.mps, "is_available", lambda: mps)

    return set_up


@pytest.mark.parametrize(
    ("cuda", "mps", "expected"),
    [(True, True, "cuda:0"), (False, True, "mps"), (False, False, "cpu")],
)
def test_auto_prefers_cuda_then_mps_then_cpu(machine, cuda, mps, expected):
    machine(cuda=cuda, mps=mps)
    assert resolve_device("auto") == expected


def test_an_explicit_available_device_is_kept(machine):
    machine(cuda=True, mps=True)
    assert resolve_device("cpu") == "cpu"
    assert resolve_device("mps") == "mps"
    assert resolve_device("cuda:1") == "cuda:1"


@pytest.mark.parametrize("requested", ["mps", "cuda", "cuda:0"])
def test_an_unavailable_device_is_refused(machine, requested):
    machine(cuda=False, mps=False)
    with pytest.raises(ValueError, match="not available"):
        resolve_device(requested)


@pytest.mark.parametrize("requested", ["tpu", "tpu:0"])
def test_tpu_is_listed_but_not_supported_yet(machine, requested):
    machine(cuda=True, mps=True)
    with pytest.raises(ValueError, match="not supported yet"):
        resolve_device(requested)


@pytest.mark.parametrize("requested", ["gpu", "xla", ""])
def test_an_unknown_device_is_refused(machine, requested):
    machine(cuda=True, mps=True)
    with pytest.raises(ValueError, match="unknown device"):
        resolve_device(requested)


@pytest.mark.parametrize(
    "requested", ["cpu:0", "cpu:garbage", "mps:1", "cuda:abc", "cuda:", "cuda:-1", "cuda:0:1"]
)
def test_malformed_names_are_refused(machine, requested):
    machine(cuda=True, mps=True)
    with pytest.raises(ValueError, match="unknown device"):
        resolve_device(requested)


def test_a_cuda_index_beyond_the_gpus_present_is_refused(machine):
    machine(cuda=True, mps=False, gpus=2)
    assert resolve_device("cuda:1") == "cuda:1"
    with pytest.raises(ValueError, match="not available"):
        resolve_device("cuda:2")
    with pytest.raises(ValueError, match="not available"):
        resolve_device("cuda:999")
