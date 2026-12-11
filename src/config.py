"""The config, and what every run sets up first: the seed, the device, the mixed precision."""
from __future__ import annotations

import random
from pathlib import Path

import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parent.parent


def load_config(path: str | Path = ROOT / "configs" / "reference.yaml") -> dict:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def bf16_native() -> bool:
    """Whether the GPU computes in bfloat16 itself (Ampere and later, compute capability 8 or more).

    Not torch.cuda.is_bf16_supported(): newer PyTorch counts emulated bfloat16
    too and says yes on a T4, whose cuDNN then has no bfloat16 convolution
    ("GET was unable to find an engine to execute this computation").
    """
    return torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 8


def autocast(dev: torch.device, enabled: bool = True, fp16: bool = False):
    """bfloat16 on a GPU that has it (Ampere and later); full precision everywhere else.

    `fp16` (src/train.py --t4): float16 on a GPU without bfloat16, such as the
    T4; the caller must scale the loss (torch.amp.GradScaler).
    """
    if enabled and dev.type == "cuda" and bf16_native():
        return torch.autocast(dev.type, dtype=torch.bfloat16)
    if enabled and fp16 and dev.type == "cuda":
        return torch.autocast(dev.type, dtype=torch.float16)
    return torch.autocast(dev.type, enabled=False)
