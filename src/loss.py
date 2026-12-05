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
"""
from __future__ import annotations

import torch
import torch.nn as nn

LOSSES = ("mse", "bce")


def to_prediction(out: torch.Tensor) -> torch.Tensor:
    """The network's raw output as usability in [0, 1]: the sigmoid, in full precision."""
    return torch.sigmoid(out.float())


def loss_fn(out: torch.Tensor, y: torch.Tensor, kind: str = "mse") -> torch.Tensor:
    """The training loss of the logits `out` against the labels `y` in [0, 1]."""
    if kind == "mse":
        return nn.functional.mse_loss(to_prediction(out), y)
    if kind == "bce":
        return nn.functional.binary_cross_entropy_with_logits(out.float(), y)
    raise ValueError(f"unknown loss {kind!r}; one of {LOSSES}")
