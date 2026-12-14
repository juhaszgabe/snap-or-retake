#!/usr/bin/env python3
"""How much the phone page's preprocessing moves the predictions, against the training pipeline's (plan E2.C).

    python scripts/export_onnx.py models/convnext_tiny_768_aug_lwb_rot90/convnext_tiny_768_fold2_seed42.pt \\
        --out models/phone/fold2.onnx --check 0
    python scripts/phone_parity.py models/phone/fold2.onnx \\
        --val models/convnext_tiny_768_aug_lwb_rot90/convnext_tiny_768_fold2_seed42_val.csv

Two ways to the same network input, from the same original photograph:

  training  data/raw -> a 1024 px copy (src/prepare.py: PIL, Lanczos, JPEG 95) -> grey (OpenCV)
            -> area averaging to fit the canvas -> letterbox on mid-grey (src/data.py)
  phone     data/raw -> grey (ITU-R 601, as phone/preprocess.js) -> area averaging straight to
            fit the canvas -> letterbox (phone/preprocess.js; it matches OpenCV's INTER_AREA
            within one grey level)

Both go through the same ONNX model, for the validation photographs of the
fold the model never saw (eval_ok only, from the fold's *_val.csv, which also
gives the labels). Printed: the RMSE of each against the labels, and how far
the two predictions are apart (mean, 95th percentile, largest). The browser
decodes the JPEG itself, which is not emulated; everything after that is.

Needs onnxruntime. CPU only; about 1 s per photograph and pipeline for a 768 px ConvNeXt-tiny.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data import GREY, letterbox  # noqa: E402


def phone_input(raw: Path, size: int) -> np.ndarray:
    """phone/preprocess.js's letterbox, in OpenCV: grey from RGB, one area-averaging step, mid-grey canvas."""
    im = cv2.cvtColor(cv2.imread(str(raw), cv2.IMREAD_COLOR), cv2.COLOR_BGR2GRAY)
    h, w = im.shape
    s = min(size / h, size / w)
    nw, nh = round(w * s), round(h * s)
    if s < 1:
        im = cv2.resize(im, (nw, nh), interpolation=cv2.INTER_AREA)
    out = np.full((size, size), GREY, np.uint8)
    top, left = (size - nh) // 2, (size - nw) // 2
    out[top:top + nh, left:left + nw] = im
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("model", help="an .onnx file from scripts/export_onnx.py (a fold checkpoint, so that the photographs are unseen)")
    ap.add_argument("--val", required=True, help="that fold's *_val.csv (image_id, usability, eval_ok)")
    ap.add_argument("--raw", default="data/raw/train")
    ap.add_argument("--cache", default="data/work/reference/train_1024")
    ap.add_argument("--limit", type=int, default=0, help="only the first N photographs (0: all)")
    a = ap.parse_args()
    import onnxruntime as ort

    size = json.loads(Path(a.model).with_suffix(".json").read_text())["size"]
    sess = ort.InferenceSession(a.model, providers=["CPUExecutionProvider"])
    df = pd.read_csv(a.val)
    df = df[df["eval_ok"] == 1].reset_index(drop=True)
    if a.limit:
        df = df.head(a.limit)

    def run(x: np.ndarray) -> float:
        return float(sess.run(None, {"image": x[None, None].astype(np.float32) / 255})[0][0])

    t, train_p, phone_p = time.time(), [], []
    for n, i in enumerate(df["image_id"], 1):
        train_p.append(run(letterbox(Path(a.cache) / f"{i}.jpg", size)))
        phone_p.append(run(phone_input(Path(a.raw) / f"{i}.jpg", size)))
        if n % 50 == 0:
            print(f"{n} / {len(df)} ({time.time() - t:.0f} s)", flush=True)
    y = df["usability"].to_numpy()
    tr, ph = np.array(train_p), np.array(phone_p)
    d = np.abs(ph - tr)
    rmse = lambda p: float(np.sqrt(np.mean((p - y) ** 2)))  # noqa: E731
    print(f"\n{len(df)} validation photographs (eval_ok) of {Path(a.val).name}, {Path(a.model).name}, one view")
    print(f"  RMSE, training preprocessing: {rmse(tr):.4f}")
    print(f"  RMSE, phone preprocessing:    {rmse(ph):.4f}")
    print(f"  |phone - training| per photograph: mean {d.mean():.4f}, 95th percentile {np.quantile(d, 0.95):.4f}, "
          f"largest {d.max():.4f}; mean phone - training {np.mean(ph - tr):+.4f}")


if __name__ == "__main__":
    main()
