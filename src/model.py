"""The network: lab 4's SmallCNN, how the config builds it, and how a checkpoint gives it back.

The network returns a logit. Turning that into a usability prediction is the
job of src/loss.py, so that the loss and the prediction can never disagree.
"""
from __future__ import annotations

import math
from pathlib import Path

import torch
import torch.nn as nn
from torchvision import models

# lab 6: the statistics the ImageNet networks were trained with, per RGB channel
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

def conv_block(c_in: int, c_out: int, stride: int = 1, kernel: int = 3) -> nn.Sequential:
    """Convolution, BatchNorm, ReLU. No bias in the convolution: the norm would subtract it again."""
    return nn.Sequential(
        nn.Conv2d(c_in, c_out, kernel, stride=stride, padding=kernel // 2, bias=False),
        nn.BatchNorm2d(c_out),
        nn.ReLU(inplace=True),
    )


class SmallCNN(nn.Module):
    """Lab 4's network: a strided stem, conv-pool blocks, average and maximum pooling, one logit.

    The 7 x 7 stride-4 stem reads every pixel of the 768 px page and hands a
    192 px map to the blocks; that is what made 768 px affordable in lab 4.
    The pooling concatenates the mean over all positions ("how sharp is the
    page overall") with the maximum ("how strong is the strongest response
    anywhere"). The forward pass returns a logit; src/loss.py turns it into a
    prediction.

    The network standardises its own input with the mean and standard
    deviation of the training pixels, stored in the checkpoint, so that
    prediction cannot forget to do it.
    """

    def __init__(self, widths=(8, 16, 32, 64), stem_stride: int = 4, stem_kernel: int = 7,
                 dropout: float = 0.0, prior: float = 0.5):
        super().__init__()
        layers = [conv_block(1, widths[0], stride=stem_stride, kernel=stem_kernel)]
        for c_in, c_out in zip(widths[:-1], widths[1:], strict=True):
            layers += [conv_block(c_in, c_out), nn.MaxPool2d(2)]
        self.features = nn.Sequential(*layers)
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(2 * widths[-1], 1)
        self.register_buffer("in_mean", torch.tensor(0.5))
        self.register_buffer("in_std", torch.tensor(0.25))

        # He initialisation for the ReLU stack (lecture 4); the head starts
        # with tiny weights and its bias at logit(prior), so that step 0
        # predicts the training mean instead of 0.5.
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
        p = min(max(float(prior), 1e-3), 1 - 1e-3)
        nn.init.normal_(self.head.weight, std=1e-3)
        nn.init.constant_(self.head.bias, math.log(p / (1 - p)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x, k = unbag(x)
        f = self.features((x - self.in_mean) / self.in_std)
        f = torch.cat([f.mean((2, 3)), f.amax((2, 3))], dim=1)
        return self.head(self.drop(bag_mean(f, k))).squeeze(1)


def unbag(x: torch.Tensor) -> tuple[torch.Tensor, int]:
    """Bags of crops (N, K, 1, H, W) as one batch of N * K crops, and K; whole photographs pass with K = 0."""
    if x.dim() == 5:
        return x.flatten(0, 1), x.shape[1]
    return x, 0


def bag_mean(f: torch.Tensor, k: int) -> torch.Tensor:
    """The pooled features of each photograph's K crops averaged into one row per photograph (K = 0: as they are)."""
    return f.view(-1, k, f.shape[1]).mean(1) if k else f

def split_backbone(arch: str, pretrained: bool, drop_path: float | None = None) -> tuple[nn.Module, nn.Module, int]:
    """An ImageNet network cut in two: the trunk, the last stage, and that stage's width.

    `arch` is a torchvision name (resnet18, convnext_tiny, ...) or "timm:" and
    a timm ConvNeXt with its weights' tag, such as
    "timm:convnext_tiny.fb_in22k_ft_in1k" (pretrained on ImageNet-22k, then
    fine-tuned on ImageNet-1k; the config's `model.timm`). timm's ConvNeXt is
    cut where torchvision's is: the trunk is the stem and stages 1-3, the tail
    the stride-32 stage 4 with the downsampling in front of it, followed by
    the network's own final LayerNorm (see below).

    `drop_path` sets the network's stochastic depth (the probability, growing
    towards the last block, that a residual block is skipped during training);
    None keeps the library's default (torchvision: ConvNeXt-tiny 0.1, -small
    0.4, EfficientNet 0.2; timm: 0, so set it in the config). ResNets have none.
    """
    if arch.startswith("timm:"):
        import timm                                   # only needed for these networks
        extra = {} if drop_path is None else {"drop_path_rate": float(drop_path)}
        net = timm.create_model(arch[len("timm:"):], pretrained=pretrained, **extra)
        if not hasattr(net, "stages") or len(net.stages) != 4:
            raise ValueError(f"{arch}: only timm's four-stage ConvNeXt networks are supported")
        # The classifier's Linear is left out, as torchvision's is, but its LayerNorm is kept
        # at the end of the tail, applied at every position before the pooling: the 22k
        # weights' last stage puts out features about 10 x larger than torchvision's
        # (mean |value| 1.3 against 0.14, peaks near 280 against 7, measured on training
        # photographs), and without their own norm the head's first steps overshoot.
        return nn.Sequential(net.stem, *net.stages[:3]), nn.Sequential(net.stages[3], net.head.norm), net.num_features
    extra = {} if drop_path is None else {"stochastic_depth_prob": float(drop_path)}
    if extra and arch.startswith("resnet"):
        raise ValueError("drop_path: torchvision's ResNets have no stochastic depth")
    net = getattr(models, arch)(weights="DEFAULT" if pretrained else None, **extra)   # None: random weights
    if arch.startswith("resnet"):
        trunk = nn.Sequential(net.conv1, net.bn1, net.relu, net.maxpool,   # the input block: stride 4
                              net.layer1, net.layer2, net.layer3)
        # net.fc reads exactly what layer4 puts out: 512 for resnet18/34, 2048 for resnet50+
        return trunk, net.layer4, net.fc.in_features
    if arch.startswith(("efficientnet", "convnext")):
        # `features` is a list of stages; from index 6 on they run at stride 32, as layer4 does.
        # The classifier's last Linear reads what the tail puts out: 1280 for efficientnet_b0,
        # 768 for convnext_tiny. ConvNeXt's LayerNorm before that Linear is left out with it.
        return net.features[:6], net.features[6:], net.classifier[-1].in_features
    raise ValueError(f"unknown backbone {arch!r}")


class PretrainedCNN(nn.Module):
    """An ImageNet network with its classifier replaced by lab 4's head: one logit."""

    def __init__(self, arch: str = "resnet18", pretrained: bool = True, freeze: str = "none",
                 dropout: float = 0.0, prior: float = 0.5, drop_path: float | None = None):
        super().__init__()
        self.trunk, self.tail, width = split_backbone(arch, pretrained, drop_path)
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(2 * width, 1)                   # [mean | max] of `width` channels in, 1 out
        # buffers, not parameters: saved in the checkpoint and moved by .to(device), never trained
        self.register_buffer("rgb_mean", torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1))
        self.register_buffer("rgb_std", torch.tensor(IMAGENET_STD).view(1, 3, 1, 1))

        # the head starts as SmallCNN's does: the untrained network predicts the training mean
        p = min(max(float(prior), 1e-3), 1 - 1e-3)
        nn.init.normal_(self.head.weight, std=1e-3)
        nn.init.constant_(self.head.bias, math.log(p / (1 - p)))
        # TASK 2a: the parts that do not learn
        self.frozen = {"none": [], "trunk": [self.trunk],
                       "backbone": [self.trunk, self.tail]}[freeze]
        for part in self.frozen:
            part.requires_grad_(False)                                                         # TODO 8: no gradient for this part

    def train(self, mode: bool = True) -> "PretrainedCNN":
        super().train(mode)
        for part in self.frozen:          # frozen BatchNorm keeps ImageNet's statistics
            part.eval()
        return self

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (N, 1, H, W) grey photographs in [0, 1], as Photos returns them, or
        # (N, K, 1, H, W) bags of K crops, as Crops returns them: every crop goes
        # through the network on its own, and the photograph's K pooled feature
        # rows are averaged before the head, so it still gives one logit per photograph
        x, k = unbag(x)
        x = x.expand(-1, 3, -1, -1)                           # grey -> R = G = B, a view with no copy
        x = (x - self.rgb_mean) / self.rgb_std                # standardised like ImageNet
        f = self.tail(self.trunk(x))
        f = torch.cat([f.mean((2, 3)), f.amax((2, 3))], dim=1)   # (N [* K], 2 * width)
        return self.head(self.drop(bag_mean(f, k))).squeeze(1)

def build_model(cfg: dict, prior: float = 0.5, pretrained: bool = True) -> nn.Module:
    """The network the config names. `pretrained=False` only skips the ImageNet download
    (load_checkpoint overwrites every weight anyway)."""
    m = cfg["model"]
    name = m.get("name", "smallcnn")
    if name == "smallcnn":
        return SmallCNN(m["widths"], m["stem_stride"], m["stem_kernel"], m["dropout"], prior)
    # `model.timm` names a timm network and its weights; `model.name` is then only the run's label
    arch = f"timm:{m['timm']}" if m.get("timm") else name
    return PretrainedCNN(arch, pretrained=pretrained and m.get("pretrained", True),
                         freeze=m.get("freeze", "none"), dropout=m.get("dropout", 0.0), prior=prior,
                         drop_path=m.get("drop_path"))


def init_backbone(model: nn.Module, path: str | Path) -> int:
    """The trunk and tail of `model` set from a checkpoint (src/pretrain.py writes one); the head is kept.

    The config's `model.init_from`, read by src/train.py only: the trained
    checkpoint then holds every weight, so prediction never needs this file.
    The pretraining's head scored degradations, not usability; the head here
    keeps its fresh start at the training mean. Raises if the networks differ.
    """
    ck = torch.load(path, map_location="cpu", weights_only=False)
    sd = {k: v for k, v in ck["state_dict"].items() if not k.startswith("head.")}
    missing, unexpected = model.load_state_dict(sd, strict=False)
    missing = [k for k in missing if not k.startswith("head.")]
    if missing or unexpected:
        raise ValueError(f"{path} does not fit this network: missing {missing[:3]}, unexpected {unexpected[:3]}")
    return len(sd)


def load_checkpoint(path: str | Path) -> tuple[nn.Module, dict]:
    ck = torch.load(path, map_location="cpu", weights_only=False)
    cfg = ck["config"]
    model = build_model(cfg, pretrained=False)
    model.load_state_dict(ck["state_dict"])
    return model, cfg
