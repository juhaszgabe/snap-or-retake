"""The loss, and how the network's output becomes a prediction: one pair, kept in one file.

The network returns a raw number (a logit). `to_prediction` maps it into
[0, 1], the range of the label; `loss_fn` scores that prediction. Training
(train.py), the checks (scripts/sanity.py) and prediction (src/evaluate.py,
hence predict.py) all use these two, so if you change what the output means
(another activation, classes instead of a number, ...), change both here and
every part of the pipeline follows. Changing one without the other trains a
model whose predictions mean something else than what it was trained for,
and nothing raises an error.

Two losses, chosen by the config's `train.loss`; both are minimised by the
mean label of photographs that look alike, so both aim at the RMSE:

  mse (the default)  the square of the metric. Its gradient with respect to the
                     logit is 2 (p - y) p (1 - p): weak where the prediction
                     is near 0 or 1, even when it is far from the label;
  bce                binary cross-entropy against the label in [0, 1] (a soft
                     label). Its gradient is (p - y), as strong for a
                     confident wrong prediction as for an unsure one. AdamW
                     evens out the overall scale of the gradient, so what
                     changes is the weighting between photographs: relative
                     to one predicted at 0.5, a degraded page predicted at
                     0.85 gets about twice the weight it gets with mse.

With the config's `train.label_weights` every photograph's loss is weighted
by test_like_weight: the test set's labels are more spread out than the
training set's (the README's constant, the training mean 0.748, scores 0.230
on the folds and 0.280 on the public leaderboard), so the weights make the
training labels as spread out as the test's, lifting the badly degraded pages.
That trains for the test's mix of photographs (label shift) instead of the
training set's; scripts/label_shift.py scores a model on the same weights.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

LOSSES = ("mse", "bce")


def to_prediction(out: torch.Tensor) -> torch.Tensor:
    """The network's raw output as usability in [0, 1]: the sigmoid, in full precision."""
    return torch.sigmoid(out.float())


def loss_fn(out: torch.Tensor, y: torch.Tensor, kind: str = "mse",
            weight: torch.Tensor | None = None) -> torch.Tensor:
    """The training loss of the logits `out` against the labels `y` in [0, 1].

    `weight` (one per photograph, averaging 1 over the training set) scales
    each photograph's loss; the batch's loss is the mean of the weighted losses.
    """
    if kind == "mse":
        each = (to_prediction(out) - y) ** 2
    elif kind == "bce":
        each = nn.functional.binary_cross_entropy_with_logits(out.float(), y, reduction="none")
    else:
        raise ValueError(f"unknown loss {kind!r}; one of {LOSSES}")
    return (each * weight).mean() if weight is not None else each.mean()


def test_like_lambda(y, centre: float, target_rmse: float) -> float:
    """lam such that the weights exp(lam (y - centre)^2) make the weighted mean of (y - centre)^2 equal target_rmse^2.

    The least-informative (maximum entropy) reweighting of the labels `y` that
    gives them the spread a constant `centre` scoring `target_rmse` implies.
    0 when the labels are already that spread out.
    """
    z = (np.asarray(y, dtype=np.float64) - centre) ** 2
    target = target_rmse ** 2

    def moment(lam: float) -> float:
        w = np.exp(lam * (z - z.max()))
        return float((w * z).sum() / w.sum())

    if moment(0.0) >= target:
        return 0.0
    lo, hi = 0.0, 1.0
    while moment(hi) < target:
        hi *= 2
        if hi > 1e4:
            raise ValueError("the labels cannot be reweighted to that spread")
    for _ in range(100):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if moment(mid) < target else (lo, mid)
    return lo


def test_like_weight(y, lam: float, centre: float, norm: float = 1.0):
    """exp(lam (y - centre)^2) / norm, for numpy arrays or tensors alike."""
    lib = torch if isinstance(y, torch.Tensor) else np
    return lib.exp(lam * (y - centre) ** 2) / norm


def label_weights(y, spec: dict) -> tuple[np.ndarray, str]:
    """The config's `train.label_weights` for the labels `y`: one weight per photograph, averaging 1.

    Two forms:
      {centre, target_rmse}   exp(lam (y - centre)^2), lam from test_like_lambda (the README's constant);
      {file}                  a step function of the label: the band weights pi_test / pi_train that
                              scripts/label_shift.py estimated from the test photographs' predictions
                              (BBSE; `band_edges`, `band_weights` in its label_shift.json).
    """
    y = np.asarray(y, dtype=np.float64)
    if spec.get("file"):
        import json
        from pathlib import Path
        js = json.loads(Path(spec["file"]).read_text(encoding="utf-8"))
        edges, bw = np.asarray(js["band_edges"]), np.asarray(js["band_weights"], dtype=np.float64)
        band = np.clip(np.searchsorted(edges, y, side="right") - 1, 0, len(bw) - 1)
        w, how = bw[band], f"bands from {spec['file']}"
    else:
        lam = test_like_lambda(y, spec["centre"], spec["target_rmse"])
        w, how = test_like_weight(y, lam, spec["centre"]), f"lam {lam:.2f}"
    w = w / w.mean()
    return w, (f"{how}, weights {w.min():.2f}-{w.max():.2f}, "
               f"effective sample size {w.sum() ** 2 / (w ** 2).sum():.0f} of {len(w)}")
