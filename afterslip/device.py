"""Choose the torch device for training and evaluation (milestone 1.5, NFR-PORT-02).

Configs and command lines name a device as a string: "cpu", "mps" (Apple GPU), "cuda" or
"cuda:N" (NVIDIA GPU N), or "auto"; case does not matter. `resolve_device` turns that
request into the device a run actually uses, so the run record (afterslip.runs) names a real
device, never "auto".

Rules:
- "auto" picks the first available of CUDA ("cuda:0"), MPS ("mps"), CPU ("cpu").
- Accepted names, exactly: "cpu", "mps", "cuda", and "cuda:N" with N a non-negative integer
  (digits only). An index is allowed only for CUDA: "cpu:0", "mps:1", "cuda:abc", "cuda:"
  and "cuda:0:1" are refused as "unknown device", so a typo stops the run here instead of
  failing later inside torch.
- An explicit request is kept if that device is available here: CUDA at all for "cuda",
  and GPU number N present (N < torch.cuda.device_count()) for "cuda:N"; otherwise it is
  refused as "not available". A run never silently falls back to another device: a
  measured time or a result would then belong to a device nobody asked for.
- "tpu" and "tpu:N" are refused as "not supported yet"; anything else as "unknown device".

Availability is checked only through torch.cuda.is_available(), torch.cuda.device_count()
and torch.backends.mps.is_available(); the tests replace these three calls to simulate
other machines.

"auto" is a preference order over the devices available, not a speed ranking: availability
does not establish speed. On an Apple M2 Pro, fine-tuning ran about 1.5x slower on MPS than
on the CPU (docs/setup.md §6.6), so the fine-tuning config names its device explicitly.

TPU is listed but not supported: PyTorch reaches a TPU only through the separate torch_xla
package (Linux, Google Cloud TPU VMs or Colab), which compiles traced graphs instead of
running each operation; upstream ReinFlow targets CUDA; and the rollout exchanges small
batches between the CPU simulator and the device every step, the pattern XLA handles worst.
Supporting it is a port with its own tests on a cloud TPU.
"""

from __future__ import annotations

import re

import torch

AUTO_ORDER = ("cuda", "mps", "cpu")  # preference order for "auto"
NOT_YET_SUPPORTED = ("tpu",)  # accepted names that are refused until supported


_NAME = re.compile(r"(cpu|mps|cuda)(?::(\d+))?", re.ASCII)  # the whole name; an index only for CUDA


def _available(kind: str, index: int | None = None) -> bool:
    if kind == "cuda":
        return torch.cuda.is_available() and (index is None or index < torch.cuda.device_count())
    if kind == "mps":
        return torch.backends.mps.is_available()
    return kind == "cpu"


def resolve_device(requested: str) -> str:
    """Return the device a run should use for `requested` (see the module docstring)."""
    name = requested.strip().lower()
    if name == "auto":
        kind = next(k for k in AUTO_ORDER if _available(k))  # the CPU is always available
        return "cuda:0" if kind == "cuda" else kind
    if name.split(":", 1)[0] in NOT_YET_SUPPORTED:
        raise ValueError(f"device {requested!r} is not supported yet (needs torch_xla)")
    match = _NAME.fullmatch(name)
    if match is None or (match[2] is not None and match[1] != "cuda"):
        raise ValueError(f"unknown device {requested!r}; use auto, cpu, mps, cuda or cuda:N")
    index = None if match[2] is None else int(match[2])
    if not _available(match[1], index):
        raise ValueError(f"device {requested!r} is not available on this machine")
    return name
