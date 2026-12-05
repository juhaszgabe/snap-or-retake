#!/usr/bin/env python3
"""Average the validation predictions of several models, fold by fold, for an ensemble's out-of-fold RMSE.

    python scripts/ensemble_val.py models/convnext_tiny_768_tta models/convnext_tiny_1024x768 --out models/ensemble_768_1024x768
    python scripts/ensemble_val.py models/a models/b models/c --fit-weights --out models/ensemble_abc_weighted
    python scripts/oof.py models/ensemble_768_1024x768

Every model folder holds one *_fold<k>_*_val.csv per fold (train.py or
rescore.py wrote them). For each fold the predictions of the models are
averaged photograph by photograph.

Without --fit-weights the weights are equal, as src.predict averages the
checkpoints for the test set; so the out-of-fold score measures the
submission that `python -m src.predict <all fold checkpoints>` writes.

With --fit-weights each fold's weights are fitted on the other three folds
only (non-negative, summing to 1, in steps of 0.05, least squares on their
eval_ok photographs), then applied to the fold. No fold's score uses weights
that saw its own labels, so the out-of-fold RMSE stays honest. The weights
fitted on all four folds are printed at the end: those are the ones for the
test set (scripts/blend.py).

Writes ensemble_fold<k>_val.csv into --out, in train.py's format, for oof.py.
"""
from __future__ import annotations

import argparse
import itertools
import sys
from pathlib import Path

import numpy as np
import pandas as pd

KEYS = ["image_id", "usability", "eval_ok", "family"]
STEP = 20                                   # weights in steps of 1/20 = 0.05


def fold_file(folder: Path, k: int) -> Path:
    files = sorted(folder.glob(f"*_fold{k}_*_val.csv"))
    if len(files) != 1:
        sys.exit(f"expected one *_fold{k}_*_val.csv in {folder}, found {len(files)}")
    return files[0]


def simplex(n: int) -> np.ndarray:
    """Every weight vector of n non-negative multiples of 1/STEP that sum to 1."""
    return np.array([w for w in itertools.product(range(STEP + 1), repeat=n) if sum(w) == STEP]) / STEP


def best_weights(P: np.ndarray, y: np.ndarray, grid: np.ndarray) -> np.ndarray:
    """The grid's weight vector with the lowest squared error of P @ w against y (P: photographs x models)."""
    err = ((P @ grid.T - y[:, None]) ** 2).mean(axis=0)
    return grid[int(np.argmin(err))]


def main() -> int:
    ap = argparse.ArgumentParser(description="Average several models' fold predictions")
    ap.add_argument("model_dirs", nargs="+", help="folders with four *_fold<k>_*_val.csv files each")
    ap.add_argument("--out", required=True, help="the folder for the averaged *_val.csv files")
    ap.add_argument("--folds", type=int, default=4)
    ap.add_argument("--fit-weights", action="store_true",
                    help="fit each fold's weights on the other folds instead of equal weights")
    a = ap.parse_args()
    n = len(a.model_dirs)
    if n < 2:
        sys.exit("an ensemble needs at least two model folders")

    folds = []                                  # per fold: the photographs and a (photographs x models) matrix
    for k in range(a.folds):
        frames = [pd.read_csv(fold_file(Path(d), k)) for d in a.model_dirs]
        base = frames[0][KEYS].sort_values("image_id").reset_index(drop=True)
        cols = []
        for d, f in zip(a.model_dirs, frames, strict=True):
            f = f.sort_values("image_id").reset_index(drop=True)
            if not f[KEYS].equals(base):     # the same photographs and labels, or the folds differ
                sys.exit(f"fold {k}: {d} does not hold the same validation photographs as {a.model_dirs[0]}")
            cols.append(f["pred"].to_numpy())
        folds.append((base, np.stack(cols, axis=1)))

    grid = simplex(n) if a.fit_weights else None
    names = [Path(d).name for d in a.model_dirs]

    def fit(ks) -> np.ndarray:
        ok = [b["eval_ok"].to_numpy() == 1 for b, _ in (folds[j] for j in ks)]
        P = np.concatenate([folds[j][1][m] for j, m in zip(ks, ok)])
        y = np.concatenate([folds[j][0]["usability"].to_numpy()[m] for j, m in zip(ks, ok)])
        return best_weights(P, y, grid)

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for k, (base, P) in enumerate(folds):
        w = fit([j for j in range(a.folds) if j != k]) if a.fit_weights else np.full(n, 1 / n)
        base.assign(pred=P @ w).to_csv(out / f"ensemble_fold{k}_val.csv", index=False)
        if a.fit_weights:
            print(f"fold {k}: weights fitted on the other folds " + ", ".join(f"{m} {x:.2f}" for m, x in zip(names, w)))
    if a.fit_weights:
        w = fit(range(a.folds))
        print("for the test set (fitted on all folds): " + " ".join(f"{m}:{x:.2f}" for m, x in zip(names, w)))
    print(f"{n} models averaged -> {out}; score with: python scripts/oof.py {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
