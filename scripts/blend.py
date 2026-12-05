#!/usr/bin/env python3
"""A weighted average of several submissions: the test-set side of `ensemble_val.py --fit-weights`.

    python -m src.predict models/a/*_foldall_*.pt --tta --out submissions/a.csv     # one submission per model
    python -m src.predict models/b/*_foldall_*.pt --tta --out submissions/b.csv
    python scripts/blend.py submissions/a.csv:0.6 submissions/b.csv:0.4 --out submissions/ab.csv

Every file is a submission (image_id, usability) of the same test photographs;
each `file:weight` pair gives its weight, and the weights are scaled to sum to
1. Use the weights ensemble_val.py printed "for the test set", in the same
order of models. Each photograph's prediction is still a mix of predictions
of that photograph only ("one image in, one prediction out").
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd


def main() -> int:
    ap = argparse.ArgumentParser(description="Weighted average of submissions")
    ap.add_argument("parts", nargs="+", help="file.csv:weight")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    files, weights = [], []
    for part in a.parts:
        f, _, w = part.rpartition(":")              # the last colon: C:/... paths keep theirs
        try:
            weights.append(float(w))
        except ValueError:
            sys.exit(f"{part!r} is not file.csv:weight")
        files.append(f)
    w = np.array(weights)
    if (w < 0).any() or w.sum() <= 0:
        sys.exit("weights must be non-negative and not all zero")
    w = w / w.sum()

    subs = [pd.read_csv(f) for f in files]
    ids = subs[0]["image_id"]
    for f, s in zip(files, subs, strict=True):
        if not s["image_id"].equals(ids):
            sys.exit(f"{f} does not list the same image_ids in the same order as {files[0]}")
    out = subs[0][["image_id"]].copy()
    out["usability"] = np.clip(sum(wi * s["usability"].to_numpy() for wi, s in zip(w, subs, strict=True)), 0, 1).round(5)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(a.out, index=False)
    print(" + ".join(f"{wi:.2f} x {Path(f).name}" for wi, f in zip(w, files, strict=True)) + f" -> {a.out} ({len(out)} rows)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
