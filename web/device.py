"""Which torch device this process runs models on: CUDA, else Apple MPS, else CPU.

Every model loader used to pick ``"cuda" if torch.cuda.is_available() else
"cpu"``, so on a Mac everything silently ran on the CPU. ``torch_device`` adds
MPS between the two. ``FRC_DEVICE`` (cuda / mps / cpu) overrides the choice,
e.g. ``FRC_DEVICE=cpu`` for the CPU-vs-MPS parity check
(scripts/device_parity.py). An override naming a device this build can't use
falls back to the automatic choice with a warning rather than crashing a job.

Half precision stays CUDA-only (the loaders gate it on ``startswith("cuda")``):
fp16/bf16 on MPS is untested against the CUDA numbers, so MPS runs fp32.
"""

from __future__ import annotations

import os
import sys

_VALID = ("cuda", "mps", "cpu")


def _available(torch, dev: str) -> bool:
    if dev == "cuda":
        return bool(torch.cuda.is_available())
    if dev == "mps":
        mps = getattr(torch.backends, "mps", None)
        return bool(mps is not None and mps.is_available())
    return dev == "cpu"


def torch_device() -> str:
    """``"cuda"``, ``"mps"`` or ``"cpu"`` (honouring ``FRC_DEVICE``)."""
    import torch

    want = os.environ.get("FRC_DEVICE", "").strip().lower()
    if want:
        if want in _VALID and _available(torch, want):
            return want
        print(f"  [device] FRC_DEVICE={want!r} unavailable here; choosing automatically",
              file=sys.stderr)
    for dev in ("cuda", "mps"):
        if _available(torch, dev):
            return dev
    return "cpu"
