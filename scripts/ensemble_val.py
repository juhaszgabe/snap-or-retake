#!/usr/bin/env python3
"""Average the validation predictions of several models, fold by fold, for an ensemble's out-of-fold RMSE.

    python scripts/ensemble_val.py models/convnext_tiny_768_tta models/convnext_tiny_1024x768 --out models/ensemble_768_1024x768
    python scripts/oof.py models/ensemble_768_1024x768

Every model folder holds one *_fold<k>_*_val.csv per fold (train.py or
rescore.py wrote them). For each fold the predictions of the models are
averaged photograph by photograph, with equal weights, as src.predict averages
the checkpoints for the test set; so the out-of-fold score measures the
submission that `python -m src.predict <all fold checkpoints>` writes. The
weights are fixed, not fitted on these files, which would flatter the score.

Writes ensemble_fold<k>_val.csv into --out, in train.py's format, for oof.py.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

KEYS = ["image_id", "usability", "eval_ok", "family"]


def fold_file(folder: Path, k: int) -> Path:
    files = sorted(folder.glob(f"*_fold{k}_*_val.csv"))
    if len(files) != 1:
        sys.exit(f"expected one *_fold{k}_*_val.csv in {folder}, found {len(files)}")
    return files[0]


def main() -> int:
    ap = argparse.ArgumentParser(description="Average several models' fold predictions")
    ap.add_argument("model_dirs", nargs="+", help="folders with four *_fold<k>_*_val.csv files each")
    ap.add_argument("--out", required=True, help="the folder for the averaged *_val.csv files")
    ap.add_argument("--folds", type=int, default=4)
    a = ap.parse_args()
    if len(a.model_dirs) < 2:
        sys.exit("an ensemble needs at least two model folders")

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for k in range(a.folds):
        frames = [pd.read_csv(fold_file(Path(d), k)) for d in a.model_dirs]
        base = frames[0][KEYS].sort_values("image_id").reset_index(drop=True)
        preds = []
        for d, f in zip(a.model_dirs, frames, strict=True):
            f = f.sort_values("image_id").reset_index(drop=True)
            if not f[KEYS].equals(base):     # the same photographs and labels, or the folds differ
                sys.exit(f"fold {k}: {d} does not hold the same validation photographs as {a.model_dirs[0]}")
            preds.append(f["pred"])
        res = base.assign(pred=pd.concat(preds, axis=1).mean(axis=1))
        res.to_csv(out / f"ensemble_fold{k}_val.csv", index=False)
    print(f"{len(a.model_dirs)} models averaged -> {out}; score with: python scripts/oof.py {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
