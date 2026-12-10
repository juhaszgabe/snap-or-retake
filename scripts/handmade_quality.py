#!/usr/bin/env python3
"""Plan E1: hand-made image-quality measures against the label, the baseline for the pretraining's score.

    python scripts/handmade_quality.py --out models/e1_handmade
    python scripts/handmade_quality.py --out models/e1_handmade \\
        rank=models/pretrain_rank_768/convnext_tiny_768_rank_train_scores.csv \\
        step8=models/convnext_tiny_768_aug probe=models/convnext_tiny_768_aug_rank_probe

What the rank pretraining (src/pretrain.py) learns without labels is a score
of how degraded a photograph is. The obvious question is whether it learned
more than a textbook sharpness measure, which needs no training at all. So
each training photograph (the 1024 px copy that src/prepare.py writes, grey)
gets four classic measures:

  laplacian_var   variance of the Laplacian: the standard no-reference sharpness (focus) measure
  tenengrad       mean squared Sobel gradient: edge energy, falls with blur and fading
  contrast        standard deviation of the pixels (RMS contrast)
  brightness      mean pixel value

Each, and each extra score given as name=path, is compared with the label by
Spearman's rank correlation: over all photographs, within each fold, and
within each page (the mean over pages: the same page in better and worse
photographs, where the content is fixed and only the capture differs). Then an
RMSE: the four measures (log) in a linear fit, out of fold on the same
`group_strict` folds as training, next to the constant. A model folder's
*_val.csv predictions give its out-of-fold RMSE as well.

Only eval_ok photographs count (1794), as in every reported score; so the
Spearman of the pretraining's score here differs slightly from the one
src/pretrain.py prints, which counts all 1841.

Writes `handmade_scores.csv` (one row per photograph) and `handmade_table.csv`
(one row per measure or score) to --out. No GPU; a few minutes on a laptop.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import load_config  # noqa: E402
from src.data import TARGET, assign_folds, cache_path, train_table  # noqa: E402

MEASURES = ["laplacian_var", "tenengrad", "contrast", "brightness"]


def measures(path: Path) -> dict:
    im = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if im is None:
        raise FileNotFoundError(path)
    x = im.astype(np.float64)
    gx = cv2.Sobel(x, cv2.CV_64F, 1, 0, ksize=3)
    gy = cv2.Sobel(x, cv2.CV_64F, 0, 1, ksize=3)
    return {"laplacian_var": float(cv2.Laplacian(x, cv2.CV_64F).var()),
            "tenengrad": float(np.mean(gx * gx + gy * gy)),
            "contrast": float(x.std()), "brightness": float(x.mean())}


def spearman(a: pd.Series, b: pd.Series) -> float:
    return float(a.rank().corr(b.rank()))


def rho_table(df: pd.DataFrame, col: str) -> dict:
    """Spearman of `col` against the label: all, within page (mean over pages), per fold."""
    d = df.dropna(subset=[col])
    within = [spearman(g[col], g[TARGET]) for _, g in d.groupby("page_id") if len(g) > 2]
    out = {"n": len(d), "spearman": spearman(d[col], d[TARGET]),
           "spearman_within_page": float(np.nanmean(within))}
    out.update({f"spearman_fold{k}": spearman(g[col], g[TARGET]) for k, g in d.groupby("fold")})
    return out


def rmse(a, b) -> float:
    return float(np.sqrt(np.mean((np.asarray(a) - np.asarray(b)) ** 2)))


def linear_oof(df: pd.DataFrame) -> np.ndarray:
    """The four measures (log1p, standardised on the training part) in a least-squares fit, out of fold."""
    X = np.log1p(df[MEASURES].to_numpy())
    y = df[TARGET].to_numpy()
    pred = np.empty(len(df))
    for k in sorted(df["fold"].unique()):
        tr, va = df["fold"].to_numpy() != k, df["fold"].to_numpy() == k
        mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-9
        A = np.c_[np.ones(tr.sum()), (X[tr] - mu) / sd]
        w, *_ = np.linalg.lstsq(A, y[tr], rcond=None)
        pred[va] = np.c_[np.ones(va.sum()), (X[va] - mu) / sd] @ w
    return np.clip(pred, 0, 1)


def constant_oof(df: pd.DataFrame) -> np.ndarray:
    pred = np.empty(len(df))
    for k in sorted(df["fold"].unique()):
        va = df["fold"].to_numpy() == k
        pred[va] = df.loc[~va, TARGET].mean()
    return pred


def read_scores(spec: str) -> tuple[str, pd.DataFrame, bool]:
    """name=path: a CSV with image_id and `score` (src/pretrain.py) or `pred`, or a model folder of *_val.csv.

    The flag says whether the values are predictions of the label (a model folder), so that an RMSE means something.
    """
    if "=" not in spec:
        raise SystemExit(f"expected name=path, got {spec!r}")
    name, path = spec.split("=", 1)
    p = Path(path)
    if p.is_dir():
        files = sorted(p.glob("*_val.csv"))
        if not files:
            raise SystemExit(f"no *_val.csv in {p}")
        d = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    else:
        d = pd.read_csv(p)
    col = "score" if "score" in d.columns else "pred"
    return name, d[["image_id", col]].rename(columns={col: name}), p.is_dir()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("scores", nargs="*", help="name=path: extra scores to compare (CSV or model folder)")
    ap.add_argument("--config", default="configs/convnext_tiny_768_aug.yaml", help="for the data paths and folds")
    ap.add_argument("--out", default="models/e1_handmade")
    ap.add_argument("--limit", type=int, default=None, help="only this many photographs (a short test)")
    a = ap.parse_args()

    cfg = load_config(a.config)
    df = train_table(cfg)
    df["fold"] = assign_folds(df, cfg["split"]["column"], cfg["split"]["n_folds"])
    if a.limit:
        df = df.iloc[np.linspace(0, len(df) - 1, a.limit).astype(int)].reset_index(drop=True)

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    cached = out / "handmade_scores.csv"
    if cached.exists() and not a.limit and set(pd.read_csv(cached, nrows=1).columns) >= set(MEASURES):
        m = pd.read_csv(cached)[["image_id", *MEASURES]]
        print(f"measures read from {cached}")
    else:
        rows = []
        for i, image_id in enumerate(df["image_id"]):
            rows.append({"image_id": image_id, **measures(cache_path(cfg, "train", image_id))})
            if (i + 1) % 300 == 0:
                print(f"  {i + 1} / {len(df)}", flush=True)
        m = pd.DataFrame(rows)
    df = df.merge(m, on="image_id", how="left")
    df = df[df["eval_ok"] == 1].reset_index(drop=True)

    extra, predictions = [], set()
    for spec in a.scores:
        name, d, is_model = read_scores(spec)
        df = df.merge(d, on="image_id", how="left")
        extra.append(name)
        if is_model:
            predictions.add(name)

    table = []
    for col in MEASURES + extra:
        table.append({"score": col, **rho_table(df, col)})
    # A higher measure need not mean better: the sign of the correlation is part of the result.
    df["linear_fit"] = linear_oof(df)
    df["constant"] = constant_oof(df)
    for col in ["constant", "linear_fit"]:
        r = rho_table(df, col) if col != "constant" else {"n": len(df)}
        table.append({"score": col, **r, "oof_rmse": rmse(df[col], df[TARGET])})
    for t in table:                                  # a model folder's predictions are on the label's scale
        if t["score"] in predictions and t["n"] == len(df):         # all four folds: an out-of-fold RMSE
            t["oof_rmse"] = rmse(df[t["score"]], df[TARGET])
    tab = pd.DataFrame(table)
    if not a.limit:
        df[["image_id", TARGET, "fold", "page_id", *MEASURES, *extra, "linear_fit"]].to_csv(cached, index=False)
    tab.to_csv(out / "handmade_table.csv", index=False)

    print(f"\n{len(df)} photographs (eval_ok); Spearman against the label, RMSE out of fold where it applies\n")
    cols = ["score", "spearman", "spearman_within_page"] + [c for c in tab.columns if c.startswith("spearman_fold")]
    cols += ["oof_rmse"] if "oof_rmse" in tab.columns else []
    print(tab[cols].to_string(index=False, float_format="{:.4f}".format, na_rep=""))
    print(f"\n-> {out / 'handmade_table.csv'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
