"""The optimiser's parameter groups and the learning-rate schedule (lab 4)."""
from __future__ import annotations

import math

import torch


def lr_at(step: int, total: int, warmup: float) -> float:
    """Linear warm-up, then a cosine down to zero; a factor on the base learning rate.

    `step` counts optimiser steps (batches), not epochs. The first `warmup`
    fraction of them ramps the factor from almost 0 to 1, so that the first,
    still random updates cannot throw the network far off; the rest follows
    half a cosine from 1 to 0, so that the last epoch makes only small changes
    and the final weights are a settled point rather than a random one.
    """
    w = max(1, int(total * warmup))
    if step < w:
        return (step + 1) / w
    return 0.5 * (1 + math.cos(math.pi * (step - w) / max(1, total - w)))


def param_groups(model: torch.nn.Module, weight_decay: float, lr: float,
                 backbone_lr: float = 1.0, decay_layer_scale: bool = True) -> list[dict]:
    """Weight decay on weights only, not on biases and norms (lab 4); the head learns at lr,
    the rest (the pretrained backbone) at lr * backbone_lr (lab 6). Frozen parameters are left out.

    ConvNeXt's `layer_scale` parameters (one per block, shape (C, 1, 1)) scale
    each residual branch; they have more than one dimension, so they count as
    weights and are decayed, which pulls every branch towards zero. With
    `decay_layer_scale=False` (the config's `train.decay_layer_scale: false`)
    they are treated like the norms and biases: no decay.
    """
    def decayed(n: str, p: torch.Tensor) -> bool:
        return p.ndim > 1 and (decay_layer_scale or "layer_scale" not in n)

    groups = []
    for is_head in (False, True):
        ps = [(n, p) for n, p in model.named_parameters()
              if p.requires_grad and n.startswith("head.") == is_head]
        rate = lr if is_head else lr * backbone_lr                                     # TODO 11: lr for the head, lr * backbone_lr for the rest
        groups += [{"params": [p for n, p in ps if decayed(n, p)], "weight_decay": weight_decay, "lr": rate},
                   {"params": [p for n, p in ps if not decayed(n, p)], "weight_decay": 0.0, "lr": rate}]
    return [g for g in groups if g["params"]]            # with freeze: backbone only the head is left
