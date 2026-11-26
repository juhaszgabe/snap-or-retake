"""Lab 6: the checks of TASK 1 (PretrainedCNN) and TASK 2 (freezing, the backbone's learning rate).

    python scripts/check_lab6.py            # after TASK 1: the TASK 1 lines pass, the TASK 2 lines fail
    python scripts/check_lab6.py            # after TASK 2: everything passes

Runs on a CPU in under a minute. The first run downloads the ResNet-18
weights (45 MB) into .cache/torch.
"""
from __future__ import annotations

import sys

import torch
from torchvision import models

from src.config import load_config
from src.model import PretrainedCNN, build_model
from src.optim import param_groups

TRUNK, TAIL, HEAD = 2_782_784, 8_393_728, 1_025       # ResNet-18: input block + layer1-3, layer4, Linear(1024, 1)
failed = []


def check(ok: bool, what: str, detail: str = "") -> None:
    print(f"  {'PASS' if ok else 'FAIL'}  {what}{': ' + detail if detail else ''}")
    if not ok:
        failed.append(what)


def n_params(module: torch.nn.Module, trainable_only: bool = False) -> int:
    return sum(p.numel() for p in module.parameters() if p.requires_grad or not trainable_only)


print("TASK 1: PretrainedCNN")
torch.manual_seed(0)
try:
    model = PretrainedCNN("resnet18", pretrained=True, prior=0.8).eval()
    with torch.no_grad():
        model(torch.rand(1, 1, 64, 64))
except Exception as e:                                  # a TODO still open, or a typo
    print(f"  FAIL  the network cannot be built or run yet: {type(e).__name__}: {e}")
    print("        Fill in the TODOs of TASK 1 (hints under each one), then run this again.")
    sys.exit(1)
counts = (n_params(model.trunk), n_params(model.tail), n_params(model.head))
check(counts == (TRUNK, TAIL, HEAD), "parameters of trunk, tail, head",
      f"{counts}, expected {(TRUNK, TAIL, HEAD)}")
ref = models.resnet18(weights="DEFAULT")
check(torch.equal(model.trunk[0].weight, ref.conv1.weight) and
      torch.equal(model.tail[1].conv2.weight, ref.layer4[1].conv2.weight),
      "the ImageNet weights are loaded (conv1 and layer4 equal torchvision's)")
x = torch.rand(3, 1, 512, 512)                          # three grey photographs, as Photos returns them
with torch.no_grad():
    maps = model.trunk(x.expand(-1, 3, -1, -1))
    out = model(x)
check(tuple(maps.shape) == (3, 256, 32, 32), "trunk output at 512 px", f"{tuple(maps.shape)}, expected (3, 256, 32, 32)")
check(tuple(out.shape) == (3,), "one logit per photograph", f"output shape {tuple(out.shape)}")
p = torch.sigmoid(out)
check(bool(((p - 0.8).abs() < 0.02).all()), "the untrained network predicts the prior",
      f"{p.min():.3f} to {p.max():.3f}, expected about 0.8")
check(not hasattr(model, "in_mean"), "no in_mean: the ImageNet statistics are fixed buffers")
cfg = load_config()
cfg["model"] = {"name": "resnet18", "pretrained": True, "freeze": "none", "dropout": 0.0}
check(isinstance(build_model(cfg, prior=0.8, pretrained=False), PretrainedCNN),
      "build_model returns a PretrainedCNN for model.name resnet18")

print("TASK 2: freezing and the backbone's learning rate")
try:
    for freeze, expect in (("none", TRUNK + TAIL + HEAD), ("trunk", TAIL + HEAD), ("backbone", HEAD)):
        m = PretrainedCNN("resnet18", pretrained=False, freeze=freeze).train()
        bn_training = [mod.training for mod in m.modules() if isinstance(mod, torch.nn.BatchNorm2d)]
        n_frozen_bn = {"none": 0, "trunk": 15, "backbone": 20}[freeze]   # ResNet-18 has 20 BatchNorm layers
        check(n_params(m, trainable_only=True) == expect, f"freeze={freeze}: trainable parameters",
              f"{n_params(m, trainable_only=True):,}, expected {expect:,}")
        check(bn_training.count(False) == n_frozen_bn, f"freeze={freeze}: BatchNorm layers in eval mode after train()",
              f"{bn_training.count(False)}, expected {n_frozen_bn}")
    m = PretrainedCNN("resnet18", pretrained=False, freeze="trunk")
    groups = param_groups(m, 0.01, 1e-3, 0.1)
    in_groups = sum(p.numel() for g in groups for p in g["params"])
    lrs = sorted({g["lr"] for g in groups})
    check(in_groups == TAIL + HEAD, "param_groups leaves the frozen parameters out", f"{in_groups:,}")
    check(lrs == [1e-4, 1e-3], "learning rates: backbone lr x backbone_lr, head lr", f"{lrs}")
    head_lr = {g["lr"] for g in groups if any(p is m.head.weight for p in g["params"])}
    check(head_lr == {1e-3}, "the head learns at lr", f"{head_lr}")
except (KeyError, TypeError) as e:
    print(f"  not yet: TASK 2 is not done ({type(e).__name__}: {e})")
    failed.append("TASK 2")

print("all lab 6 checks passed" if not failed else f"{len(failed)} failed: {', '.join(failed)}")
sys.exit(1 if failed else 0)