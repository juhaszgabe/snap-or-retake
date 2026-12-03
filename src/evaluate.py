"""Predictions for a loader of photographs, and the metric they are scored with."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

from src.config import autocast, device
from src.loss import to_prediction


def tta_of(cfg: dict) -> bool:
    """Whether the config asks for flip test-time augmentation (`predict: tta: true`); off by default."""
    return bool((cfg.get("predict") or {}).get("tta", False))


@torch.no_grad()
def predict(model: nn.Module, loader, amp: bool = True, tta: bool = False) -> np.ndarray:
    """Usability in [0, 1] for every photograph of the loader, in order.

    With `tta`, every photograph is also predicted mirrored left-right, the
    one augmentation the network was trained with, and the two predictions
    are averaged. Each prediction still comes from its own photograph only.
    """
    dev = device()
    model.to(dev).eval()
    out = []
    for x, _ in loader:
        x = x.to(dev, non_blocking=True)
        with autocast(dev, amp):
            p = to_prediction(model(x))
            if tta:
                p = (p + to_prediction(model(x.flip(-1)))) / 2
        out.append(p.cpu())
    return torch.cat(out).numpy()


def rmse(y: np.ndarray, p: np.ndarray) -> float:
    return float(np.sqrt(np.mean((np.asarray(y) - np.asarray(p)) ** 2)))
