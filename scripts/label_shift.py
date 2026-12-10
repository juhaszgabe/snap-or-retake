#!/usr/bin/env python3
"""A test-like validation score, and a recalibration for the test set's other label distribution (label shift).

    python scripts/label_shift.py models/ensemble_x5_bce --test-predictions models/pseudo_x5
    python scripts/label_shift.py models/ensemble_x5_bce --test-predictions models/pseudo_x5 \
        --submission submissions/ens5_bce_all.csv
    python scripts/label_shift.py models/convnext_tiny_768_aug_pl --weights-from models/pseudo_x5/label_shift.json
    python scripts/label_shift.py models/ensemble_x5_bce            # the README's constant instead (see below)

Why. The test labels are distributed otherwise than the training ones: more
badly degraded photographs (the README's constant, the training mean 0.748,
scores 0.230 on the folds and 0.280 on the public leaderboard), and those are
where the ensemble is worst (it predicts labels <= 0.4 about 0.10 too high).

What it does, on the out-of-fold predictions of one model or ensemble folder
(its four *_val.csv files, eval_ok photographs):

1. **The test's label distribution, estimated** (plans P5-2; one of two ways):
   * with --test-predictions (the default way): BBSE (Lipton, Wang and Smola,
     2018). The labels and predictions are cut into four bands (<= 0.4, 0.4-0.7,
     0.7-0.9, 0.9-1). From the out-of-fold predictions, C[i, j] is how
     often a photograph of label band j gets a prediction in band i. The test
     photographs' predictions by the same kind of models (the fold models of
     scripts/pseudo_labels.py, averaged over the four folds) give q[i], the
     share of test photographs predicted in band i. If the photographs of a
     label band look alike in both sets, q = C pi, and pi (non-negative,
     summing to 1) is the test's label distribution, regularised towards the
     training one where the bands are hard to tell apart (RLLS, --ridge).
     It uses only the test pixels, as the course allows for domain adaptation. A bootstrap gives its
     uncertainty; the README's constant score (0.280) is shown as a check of
     it, not used.
   * without: exp(lam (label - 0.748)^2), lam such that the constant scores
     the README's 0.280 (src/loss.py); uses that published number.
2. **Test-like weights**: each validation photograph weighted by pi_test / pi_train
   of its label band (or the exp form). The weighted RMSE is the "test-like"
   out-of-fold score, the yardstick for steps aimed at the leaderboard.
3. **Recalibration**: a linear map a + b * prediction, fitted with those
   weights, nested (each fold's map fitted on the other three folds); against
   the plain and the test-like score, next to the unweighted map (the earlier
   "stretch").
4. Writes label_shift.json to --out (default: the folder): the bands, pi, the
   band weights (for train.label_weights: {file: ...}) and the maps per fold
   and for all folds (for data.pseudo.map). With --submission the all-folds
   map is applied to a submission's predictions, clipped to [0, 1], written as
   *_ls.csv beside it. Each prediction still depends on its own photograph only.

On the plain out-of-fold score a recalibration must lose a little (the folds
have the training's distribution); it is meant for the test-like score.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import nnls

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.loss import test_like_lambda, test_like_weight  # noqa: E402

TRAIN_MEAN = 0.748          # README: the constant, the training mean
CONST_PUBLIC = 0.280        # README: the constant's public RMSE
EDGES = [0.0, 0.4, 0.7, 0.9, 1.0]           # four bands: wider ones keep the confusion matrix well conditioned
BANDS = ["<=0.4", "0.4-0.7", "0.7-0.9", "0.9-1"]


def load(folder: Path) -> pd.DataFrame:
    files = sorted(folder.glob("*_val.csv"))
    if len(files) != 4:
        sys.exit(f"expected 4 *_val.csv files in {folder}, found {len(files)}")
    parts = []
    for f in files:
        d = pd.read_csv(f)
        k = [int(t[4:]) for t in f.stem.split("_") if t.startswith("fold") and t[4:].isdigit()]
        parts.append(d.assign(fold=k[0] if k else len(parts)))
    d = pd.concat(parts, ignore_index=True)
    return d[d["eval_ok"] == 1].reset_index(drop=True)


def tilt(y: np.ndarray, centre: float, target_rmse: float) -> tuple[np.ndarray, float]:
    """The test-like weights of src/loss.py (the same as train.label_weights), normalised to sum to 1."""
    lam = test_like_lambda(y, centre, target_rmse)
    w = test_like_weight(y, lam, centre)
    return w / w.sum(), lam


def wrmse(y, p, w=None) -> float:
    w = np.full(len(y), 1 / len(y)) if w is None else w / w.sum()
    return float(np.sqrt(np.sum(w * (np.asarray(y) - np.asarray(p)) ** 2)))


def fit_line(p, y, w) -> tuple[float, float]:
    """Weighted least squares y ~ a + b p."""
    sw = np.sqrt(w / w.sum())
    A = np.c_[np.ones(len(p)), p] * sw[:, None]
    (a, b), *_ = np.linalg.lstsq(A, y * sw, rcond=None)
    return float(a), float(b)


def nested(d: pd.DataFrame, w_fit: np.ndarray) -> tuple[np.ndarray, dict]:
    """Each fold's predictions through the map fitted on the other three folds; and those maps, by fold."""
    out, maps = np.empty(len(d)), {}
    for k in sorted(d["fold"].unique()):
        tr, va = (d["fold"] != k).to_numpy(), (d["fold"] == k).to_numpy()
        a, b = fit_line(d.loc[tr, "pred"].to_numpy(), d.loc[tr, "usability"].to_numpy(), w_fit[tr])
        out[va] = np.clip(a + b * d.loc[va, "pred"].to_numpy(), 0, 1)
        maps[int(k)] = [a, b]
    return out, maps


def band(v) -> np.ndarray:
    return np.clip(np.searchsorted(EDGES, np.asarray(v), side="right") - 1, 0, len(BANDS) - 1)


def confusion(y, p) -> np.ndarray:
    """C[i, j]: the share of the photographs of label band j whose prediction falls in band i."""
    by, bp, n = band(y), band(p), len(BANDS)
    C = np.zeros((n, n))
    for j in range(n):
        m = by == j
        if m.sum():
            C[:, j] = np.bincount(bp[m], minlength=n) / m.sum()
    return C


def bbse(y, p, q_pred, ridge: float) -> np.ndarray:
    """The test's label-band distribution pi from q = C pi; C from (label y, prediction p), q from test predictions.

    Regularised as RLLS (Azizzadenesheli et al., 2019): `ridge` * ||pi - pi_train||^2 is added, so that
    where the matrix cannot tell two bands apart the estimate stays near the training distribution
    instead of jumping to a corner. pi is non-negative and sums to 1.
    """
    n = len(BANDS)
    C = confusion(y, p)
    q = np.bincount(band(q_pred), minlength=n) / len(q_pred)
    prior = np.bincount(band(y), minlength=n) / len(y)
    big, r = 10.0, np.sqrt(ridge)                   # the sum-to-1 constraint as a heavy extra row
    A = np.vstack([C, r * np.eye(n), big * np.ones((1, n))])
    b = np.concatenate([q, r * prior, [big]])
    pi, _ = nnls(A, b)
    return pi / pi.sum()


def test_predictions(folder: Path) -> pd.DataFrame:
    files = [folder / f"pseudo_fold{k}.csv" for k in range(4)]
    missing = [f for f in files if not f.exists()]
    if missing:
        sys.exit(f"missing {missing[0]}: run scripts/pseudo_labels.py first")
    return pd.concat([pd.read_csv(f).assign(fold=k) for k, f in enumerate(files)], ignore_index=True)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("folder", help="a model or ensemble folder with four *_val.csv files")
    ap.add_argument("--test-predictions", default=None,
                    help="scripts/pseudo_labels.py's folder: the fold models' test predictions (BBSE)")
    ap.add_argument("--weights-from", default=None,
                    help="a label_shift.json: its band weights instead of a new estimate, so that every model is "
                         "scored on the same test-like weights (estimate them once, from the teacher)")
    ap.add_argument("--submission", default=None, help="a submission CSV to recalibrate with the map fitted on all folds")
    ap.add_argument("--out", default=None, help="where label_shift.json goes (default: the folder)")
    ap.add_argument("--bootstrap", type=int, default=200)
    ap.add_argument("--ridge", type=float, default=0.01,
                    help="the pull of the estimate towards the training distribution (RLLS); 0 is plain BBSE")
    ap.add_argument("--centre", type=float, default=TRAIN_MEAN)
    ap.add_argument("--target-rmse", type=float, default=CONST_PUBLIC, help="the constant's RMSE on the test (README)")
    a = ap.parse_args()

    d = load(Path(a.folder))
    y, p = d["usability"].to_numpy(), d["pred"].to_numpy()
    const = np.full(len(y), a.centre)
    pi_train = np.bincount(band(y), minlength=len(BANDS)) / len(y)
    meta = {"from": str(a.folder), "band_edges": EDGES, "bands": BANDS, "pi_train": pi_train.tolist()}
    if a.weights_from:
        js = json.loads(Path(a.weights_from).read_text(encoding="utf-8"))
        if js.get("band_edges") != EDGES:
            sys.exit(f"{a.weights_from} has other bands ({js.get('band_edges')}) than this script ({EDGES})")
        bw = np.asarray(js["band_weights"])
        w = bw[band(y)]
        print(f"band weights from {a.weights_from}: " + ", ".join(f"{b} {v:.2f}" for b, v in zip(BANDS, bw, strict=True)))
        meta.update({"method": "weights_from", "weights_from": str(a.weights_from), "band_weights": bw.tolist()})
        how = f"band weights from {a.weights_from}"
    elif a.test_predictions:
        tp = test_predictions(Path(a.test_predictions))
        q_pred = tp["usability"].to_numpy()          # four folds' ensembles, each test photograph four times
        pi = bbse(y, p, q_pred, a.ridge)
        rng = np.random.default_rng(0)
        boot = []
        for _ in range(a.bootstrap):                 # resample the validation photographs and the test photographs
            i = rng.integers(0, len(y), len(y))
            j = rng.integers(0, len(q_pred), len(q_pred))
            boot.append(bbse(y[i], p[i], q_pred[j], a.ridge))
        lo, hi = np.percentile(np.array(boot), [5, 95], axis=0)
        bw = np.where(pi_train > 0, pi / np.maximum(pi_train, 1e-12), 0.0)
        w = bw[band(y)]
        # the constant's RMSE this distribution implies on the test (a check against the README's 0.280)
        msq = np.array([np.mean((y[band(y) == j] - a.centre) ** 2) if (band(y) == j).any() else 0 for j in range(len(BANDS))])
        implied = float(np.sqrt(np.sum(pi * msq)))
        cond = np.linalg.cond(confusion(y, p))
        print(f"BBSE (ridge {a.ridge}) from {len(q_pred)} test predictions of the fold models ({a.test_predictions}); "
              f"confusion matrix condition number {cond:.1f} "
              f"({'large: bands hard to tell apart' if cond > 10 else 'small: the bands are told apart well'}):")
        print(pd.DataFrame({"train": pi_train, "test (BBSE)": pi, "5%": lo, "95%": hi, "weight": bw},
                           index=BANDS).to_string(float_format="{:.3f}".format))
        print(f"the constant {a.centre} would score {implied:.3f} on such labels (README, public: {CONST_PUBLIC}; "
              f"folds: {wrmse(y, const):.3f})\n")
        meta.update({"method": "bbse", "ridge": a.ridge, "test_predictions": str(a.test_predictions), "pi_test": pi.tolist(),
                     "pi_test_5": lo.tolist(), "pi_test_95": hi.tolist(), "band_weights": bw.tolist(),
                     "implied_constant_rmse": implied})
        how = "band weights pi_test / pi_train"
    else:
        w, lam = tilt(y, a.centre, a.target_rmse)
        meta.update({"method": "tilt", "lambda": lam, "centre": a.centre, "target_rmse": a.target_rmse})
        how = f"exp({lam:.2f} (label - {a.centre})^2), the README's {a.target_rmse}"
    w = w / w.sum()
    ess = 1 / np.sum(w ** 2)
    meta["effective_sample_size"] = ess
    print(f"{len(d)} photographs (eval_ok); test-like weights: {how}; effective sample size {ess:.0f}; "
          f"labels <= 0.4: {np.mean(y <= 0.4):.1%} plain, {w[y <= 0.4].sum():.1%} test-like; "
          f"the constant {a.centre}: RMSE {wrmse(y, const):.4f} plain, {wrmse(y, const, w):.4f} test-like\n")

    rows, maps = [], {}
    variants = {"as is": p, "linear map, unweighted (the stretch)": nested(d, np.ones(len(d)))[0],
                "linear map, test-like weights": None}
    variants["linear map, test-like weights"], maps = nested(d, w * len(d))
    for name, q in variants.items():
        r = {"predictions": name, "plain": wrmse(y, q), "test_like": wrmse(y, q, w)}
        for k in sorted(d["fold"].unique()):
            m = (d["fold"] == k).to_numpy()
            r[f"fold{k}_plain"] = wrmse(y[m], q[m])
            r[f"fold{k}_test_like"] = wrmse(y[m], q[m], w[m])
        rows.append(r)
    tab = pd.DataFrame(rows)
    print("out-of-fold RMSE (each fold's map fitted on the other three folds):")
    print(tab[["predictions", "plain", "test_like"]].to_string(index=False, float_format="{:.4f}".format))
    print("\nby fold, test-like:")
    cols = [c for c in tab.columns if c.endswith("_test_like") and c.startswith("fold")]
    print(tab[["predictions", *cols]].to_string(index=False, float_format="{:.4f}".format))
    err = pd.DataFrame({"band": pd.Categorical(np.array(BANDS)[band(y)], BANDS), "w": w, "as is": p - y,
                        "recalibrated": variants["linear map, test-like weights"] - y})
    g = err.groupby("band", observed=True)
    print("\nmean error (prediction - label) by label band, and each band's share of the test-like weight:")
    print(pd.DataFrame({"photos": g.size(), "test_like_share": g["w"].sum(), "as is": g["as is"].mean(),
                        "recalibrated": g["recalibrated"].mean()}).to_string(float_format="{:.3f}".format))

    a_, b_ = fit_line(p, y, w * len(d))
    maps["all"] = [a_, b_]
    meta["maps"] = {str(k): v for k, v in maps.items()}
    print(f"\nthe map fitted on all four folds (test-like weights): prediction -> {a_:.4f} + {b_:.4f} * prediction, "
          f"clipped to [0, 1]")
    out_dir = Path(a.out) if a.out else Path(a.folder)
    out_dir.mkdir(parents=True, exist_ok=True)
    if a.submission:
        sub = pd.read_csv(a.submission)
        out = Path(a.submission).with_name(Path(a.submission).stem + "_ls.csv")
        new = np.clip(a_ + b_ * sub["usability"], 0, 1)
        sub.assign(usability=new).to_csv(out, index=False)
        meta["submission"] = str(a.submission)
        print(f"-> {out}  (predictions mean {sub['usability'].mean():.3f} -> {new.mean():.3f})")
    (out_dir / "label_shift.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"-> {out_dir / 'label_shift.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
