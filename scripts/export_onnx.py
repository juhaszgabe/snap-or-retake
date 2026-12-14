#!/usr/bin/env python3
"""A checkpoint as an ONNX file for the phone demo (phone/), checked against PyTorch.

    python scripts/export_onnx.py models/convnext_tiny_768_aug_lwb_rot90/convnext_tiny_768_foldall_seed42.pt \\
        --out models/phone/model.onnx --check 20 --int8

The graph takes what src/data.py's Photos gives the network: one grey
photograph letterboxed on the square canvas, float32 (1, 1, S, S) in [0, 1].
The ImageNet standardisation is already inside the network, and the sigmoid
is added here, so the output is the usability in [0, 1], shape (1,).

`--views` bakes test-time augmentation into the graph: 1 (the default, the
fastest on a phone), 2 (also mirrored) or 8 (every quarter turn, each also
mirrored; src/evaluate.py VIEWS). Each view costs one more pass.

Next to each .onnx file a .json with the canvas size and the number of views,
which the phone page reads (phone/serve.py serves it as model.json).

`--check N` runs N cached training photographs through PyTorch (float32)
and ONNX Runtime and prints the largest difference, and the CPU time per
photograph. `--int8` also writes <out stem>.int8.onnx: ONNX Runtime's
dynamic INT8 quantisation of the MatMul weights (ConvNeXt's pointwise
layers, nearly all of its weights), with its size and its largest difference
from the float32 model on the same photographs.

Needs `onnx` and `onnxruntime` (pip install onnx onnxruntime). The .onnx
files hold the trained weights: .gitignore keeps them out of git, and they
are never published (the course's rules).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data import canvas, letterbox  # noqa: E402
from src.evaluate import VIEWS, view  # noqa: E402
from src.model import load_checkpoint  # noqa: E402


class Usability(nn.Module):
    """The network with its sigmoid, averaged over `views` (src/evaluate.py VIEWS)."""

    def __init__(self, model: nn.Module, views: int = 1):
        super().__init__()
        self.model, self.views = model, VIEWS[views]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return sum(torch.sigmoid(self.model(view(x, v))) for v in self.views) / len(self.views)


def export(module: nn.Module, size: int, out: Path) -> None:
    x = torch.rand(1, 1, size, size)
    kw = dict(input_names=["image"], output_names=["usability"], opset_version=17)
    out.parent.mkdir(parents=True, exist_ok=True)
    try:
        torch.onnx.export(module, x, str(out), dynamo=False, **kw)    # the TorchScript exporter: no onnxscript needed
    except TypeError:                                               # older PyTorch: no dynamo argument
        torch.onnx.export(module, x, str(out), **kw)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("checkpoint")
    ap.add_argument("--out", required=True, help="the .onnx file to write")
    ap.add_argument("--views", type=int, default=1, choices=[1, 2, 8])
    ap.add_argument("--check", type=int, default=20, help="photographs for the PyTorch / ONNX comparison (0: none)")
    ap.add_argument("--photos", default="data/work/reference/train_1024", help="cached photographs for --check")
    ap.add_argument("--int8", action="store_true", help="also a dynamically quantised INT8 copy")
    a = ap.parse_args()

    model, cfg = load_checkpoint(a.checkpoint)
    model.eval()
    h, w = canvas(cfg["data"]["image_size"])
    if h != w:
        sys.exit(f"the phone page letterboxes on a square; this checkpoint's canvas is {h} x {w}")
    module = Usability(model, a.views).eval()
    out = Path(a.out)
    export(module, h, out)
    print(f"{a.checkpoint} -> {out} ({out.stat().st_size / 2**20:.1f} MiB), canvas {h} px, {a.views} view(s)")
    # what the phone page needs to know about the model (phone/serve.py serves it as model.json)
    meta = {"size": h, "views": a.views, "checkpoint": Path(a.checkpoint).name}
    out.with_suffix(".json").write_text(json.dumps(meta, indent=2) + "\n")

    files = [out]
    if a.int8:
        from onnxruntime.quantization import QuantType, quantize_dynamic
        q = out.with_name(out.stem + ".int8.onnx")
        quantize_dynamic(str(out), str(q), op_types_to_quantize=["MatMul"], weight_type=QuantType.QInt8)
        q.with_suffix(".json").write_text(json.dumps({**meta, "int8": True}, indent=2) + "\n")
        print(f"-> {q} ({q.stat().st_size / 2**20:.1f} MiB), INT8 MatMul weights")
        files.append(q)

    if a.check <= 0:
        return
    import onnxruntime as ort
    paths = sorted(Path(a.photos).glob("*.jpg"))[:a.check]
    if not paths:
        sys.exit(f"no photographs in {a.photos} for --check")
    xs = [letterbox(p, h)[None, None].astype(np.float32) / 255 for p in paths]
    with torch.no_grad():
        ref = np.array([float(module(torch.from_numpy(x))) for x in xs])
    for f in files:
        sess = ort.InferenceSession(str(f), providers=["CPUExecutionProvider"])
        sess.run(None, {"image": xs[0]})                                     # warm-up
        t = time.perf_counter()
        got = np.array([float(sess.run(None, {"image": x})[0][0]) for x in xs])
        ms = (time.perf_counter() - t) / len(xs) * 1000
        d = np.abs(got - ref)
        print(f"{f.name}: {len(xs)} photographs, largest |ONNX - PyTorch| {d.max():.2e} (mean {d.mean():.2e}), "
              f"CPU {ms:.0f} ms per photograph")


if __name__ == "__main__":
    main()
