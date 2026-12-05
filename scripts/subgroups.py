#!/usr/bin/env python3
"""Where two models or ensembles differ: out-of-fold RMSE by fold, photo shape, orientation and label.

    python scripts/subgroups.py step9=models/convnext_tiny_768_aug,models/convnext_tiny_1024x768,models/convnext_small_768 \
                                m1=models/ensemble_m1

Each argument is name=folder or name=folder,folder,...: one folder with four
*_fold<k>_*_val.csv files (a model, or an ensemble written by ensemble_val.py),
or several, whose predictions are averaged with equal weights, as
ensemble_val.py and src.predict do. Only eval_ok photographs count.

The test set has other photo shapes than the training set (more 1:2 and 9:16
photographs, more landscape ones). The shapes are measured on the raw
photographs of both sets (no labels needed), and the "test-weighted" lines
weight every training photograph by how much more or less common its shape
(or orientation) is on the test set. That is an estimate of the score on
photographs shaped like the test set's; it rests on few photographers per
rare shape (all 1:2 photographs are in fold 2), so read it as a hint, not a score.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

KEYS = ["image_id", "usability", "eval_ok", "family"]


def pooled(folders: list[str], folds: int) -> pd.DataFrame:
    """All folds' validation rows, the folders' predictions averaged photograph by photograph."""
    parts = []
    for k in range(folds):
        frames = []
        for d in folders:
            files = sorted(Path(d).glob(f"*_fold{k}_*_val.csv"))
            if len(files) != 1:
                sys.exit(f"expected one *_fold{k}_*_val.csv in {d}, found {len(files)}")
            frames.append(pd.read_csv(files[0]).sort_values("image_id").reset_index(drop=True))
        base = frames[0][KEYS].copy()
        for d, f in zip(folders, frames, strict=True):
            if not f[KEYS].equals(base):
                sys.exit(f"fold {k}: {d} does not hold the same validation photographs as {folders[0]}")
        base["pred"] = np.mean([f["pred"].to_numpy() for f in frames], axis=0)
        base["fold"] = k
        parts.append(base)
    out = pd.concat(parts, ignore_index=True)
    return out[out["eval_ok"] == 1]


def shapes(raw: Path, split: str) -> pd.DataFrame:
    """Photo shape (short / long side) and orientation of every raw photograph, read from the file header."""
    rows = []
    for f in sorted((raw / split).glob("*.jpg")):
        with Image.open(f) as im:
            w, h = im.size
        rows.append((f.stem, w, h))
    s = pd.DataFrame(rows, columns=["image_id", "W", "H"])
    ratio = (np.minimum(s.W, s.H) / np.maximum(s.W, s.H)).round(2)
    s["fmt"] = pd.cut(ratio, [0, .5, .6, .7, .8], labels=["1:2", "9:16", "2:3", "3:4"]).astype(str)
    s["orientation"] = np.where(s.W > s.H, "landscape", "portrait")
    return s


def rmse(d: pd.DataFrame, w=None) -> float:
    e = (d["pred"] - d["usability"]) ** 2
    return float(np.sqrt(np.average(e, weights=None if w is None else w[d.index])))


def main() -> int:
    ap = argparse.ArgumentParser(description="Out-of-fold RMSE by subgroup")
    ap.add_argument("candidates", nargs="+", help="name=folder[,folder...]")
    ap.add_argument("--raw", default="data/raw", help="train/ and test/ with the original photographs")
    ap.add_argument("--folds", type=int, default=4)
    a = ap.parse_args()

    raw = Path(a.raw)
    tr, te = shapes(raw, "train"), shapes(raw, "test")
    if tr.empty or te.empty:
        sys.exit(f"no photographs in {raw}/train or {raw}/test")

    runs = {}
    for c in a.candidates:
        name, _, folders = c.partition("=")
        if not folders:
            sys.exit(f"{c!r} is not name=folder[,folder...]")
        d = pooled(folders.split(","), a.folds).merge(tr[["image_id", "fmt", "orientation"]], on="image_id", how="left")
        if d["fmt"].isna().any():
            sys.exit(f"{name}: {int(d['fmt'].isna().sum())} validation photographs not found in {raw}/train")
        runs[name] = d.reset_index(drop=True)

    first = next(iter(runs.values()))
    for name, d in runs.items():
        if not d["image_id"].equals(first["image_id"]):
            sys.exit(f"{name} does not hold the same validation photographs as the first candidate")
    d0 = first
    d0["label"] = pd.cut(d0["usability"], [-0.01, 0.4, 0.6, 0.8, 1.0], labels=["<=0.4", "0.4-0.6", "0.6-0.8", ">0.8"]).astype(str)

    # Test-shape weights: share on the test set / share among these training photographs.
    weights = {}
    for col in ("fmt", "orientation"):
        p_test = te[col].value_counts(normalize=True)
        p_train = d0[col].value_counts(normalize=True)
        missing = sorted(set(p_test.index) - set(p_train.index))
        if missing:
            print(f"note: test {col} {missing} has no validation photographs; left out of the weighting")
        weights[col] = d0[col].map(p_test / p_train).fillna(0).to_numpy()
    both = weights["fmt"] * weights["orientation"]

    names = list(runs)
    w = max(12, *(len(n) for n in names))
    def line(label: str, n: int, vals: list[float]) -> None:
        diffs = "" if len(vals) < 2 else "   " + "  ".join(f"{v - vals[0]:+.4f}" for v in vals[1:])
        print(f"{label:<28}{n:>6}  " + "  ".join(f"{v:>{w}.4f}" for v in vals) + diffs)

    head = f"{'':<28}{'n':>6}  " + "  ".join(f"{n:>{w}}" for n in names)
    if len(names) > 1:
        head += "   " + "  ".join(f"{n} - {names[0]}" for n in names[1:])
    print(head)
    line("out-of-fold", len(d0), [rmse(runs[n]) for n in names])
    for title, col in (("fold", "fold"), ("shape", "fmt"), ("orientation", "orientation"), ("label", "label")):
        order = ["<=0.4", "0.4-0.6", "0.6-0.8", ">0.8"] if col == "label" else sorted(d0[col].unique(), key=str)
        for v in (v for v in order if (d0[col] == v).any()):
            m = (d0[col] == v).to_numpy()
            line(f"{title} {v}", int(m.sum()), [rmse(runs[n][m]) for n in names])
    print("test-weighted (estimates):")
    for title, wt in (("by shape", weights["fmt"]), ("by orientation", weights["orientation"]), ("by shape and orientation", both)):
        line(f"  {title}", len(d0), [rmse(runs[n], wt) for n in names])
    print("bias (mean prediction - label) by label:")
    for v in ("<=0.4", "0.4-0.6", "0.6-0.8", ">0.8"):
        m = (d0["label"] == v).to_numpy()
        if m.any():
            print(f"  {v:<26}{int(m.sum()):>6}  " + "  ".join(
                f"{float((runs[n]['pred'][m] - runs[n]['usability'][m]).mean()):>+{w}.4f}" for n in names))
    print("test photographs: " + ", ".join(f"{k} {v:.1%}" for k, v in te["fmt"].value_counts(normalize=True).items())
          + "; landscape " + f"{(te['orientation'] == 'landscape').mean():.1%}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
