"""Predictions for a loader of photographs, and the metric they are scored with."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

from src.config import autocast, device
from src.loss import to_prediction


def tta_of(cfg: dict) -> int:
    """How many views of each photograph the config predicts (`predict: tta:`): 1 by default.

    false: the photograph as it is (1); true: also mirrored (2, flip TTA);
    4: also upside down and upside down mirrored, for networks trained with
    the half turn (`train.rot180`).
    """
    v = (cfg.get("predict") or {}).get("tta", False)
    n = (2 if v else 1) if isinstance(v, bool) else int(v)
    if n not in VIEWS:
        raise ValueError(f"predict: tta: {v!r}: use false, true (2 views) or 4")
    return n


# the views of a batch (N, C, H, W): as it is, mirrored, upside down (a half turn), upside down mirrored
VIEWS = {1: [()], 2: [(), (-1,)], 4: [(), (-1,), (-2, -1), (-2,)]}


def views_name(n: int) -> str:
    return {1: "", 2: "flip TTA", 4: "4-view TTA"}[n]


@torch.no_grad()
def predict(model: nn.Module, loader, amp: bool = True, tta: int | bool = 1) -> np.ndarray:
    """Usability in [0, 1] for every photograph of the loader, in order.

    `tta` is the number of views (`tta_of`; True means 2, False 1). With 2,
    every photograph is also predicted mirrored left-right; with 4, also
    turned a half turn and turned and mirrored. The views' predictions are
    averaged. Each prediction still comes from its own photograph only.
    """
    n = (2 if tta else 1) if isinstance(tta, bool) else int(tta)
    dev = device()
    model.to(dev).eval()
    out = []
    for x, _ in loader:
        x = x.to(dev, non_blocking=True)
        # bfloat16 where the GPU has it; on one without (the T4) float16, safe here as no gradient flows
        with autocast(dev, amp, fp16=True):
            p = sum(to_prediction(model(x.flip(d) if d else x)) for d in VIEWS[n]) / n
        out.append(p.cpu())
    return torch.cat(out).numpy()


def rmse(y: np.ndarray, p: np.ndarray) -> float:
    return float(np.sqrt(np.mean((np.asarray(y) - np.asarray(p)) ** 2)))
