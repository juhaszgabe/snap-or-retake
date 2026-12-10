#!/usr/bin/env python3
"""Which combination of the trained models makes the best equal-weight ensemble, scored honestly.

    python scripts/ensemble_search.py --root models --baseline convnext_tiny_768_aug,convnext_tiny_1024x768_aug,convnext_small_768,convnext_tiny_in22k_768_aug
    python scripts/ensemble_search.py models/a models/b models/c models/d --max-size 4

Reads every model folder's four *_fold<k>_*_val.csv files (with --root: every
subfolder that has exactly one per fold, ensemble folders left out) and tries
every combination of up to --max-size models, their predictions averaged with
equal weights as src.predict averages checkpoints. Only eval_ok photographs count.

Trying many combinations and keeping the best flatters its score: some of its
lead is luck on these 1794 photographs. So the search is also run nested:
for each fold, the combination is chosen on the other three folds only and
scored on the fold left out. The pooled score of those four choices is what
"search, then submit the winner" can be expected to give; if it is not
better than the baseline, the search found nothing that carries over.

The models of a combination need a checkpoint trained on all photographs
(*_foldall_*.pt in the folder) to be submitted; the list says which have one.

--weights-from label_shift.json (scripts/label_shift.py) adds the test-like
score next to the plain one: each photograph weighted by its label band's
pi_test / pi_train. The search still chooses by the plain score.
--save writes the baseline, the best combination of each size, the overall
best and the nested choices (model names and scores) to a JSON file.
"""
from __future__ import annotations

import argparse
import itertools
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

KEYS = ["image_id", "usability", "eval_ok", "family"]


def fold_files(folder: Path, folds: int) -> list[Path] | None:
    out = []
    for k in range(folds):
        files = sorted(folder.glob(f"*_fold{k}_*val.csv"))
        if len(files) != 1:
            return None
        out.append(files[0])
    return out


def load(folders: list[Path], folds: int) -> tuple[pd.DataFrame, np.ndarray, list[str]]:
    """The eval_ok validation rows of all folds (labels, fold), and a photographs x models matrix of predictions."""
    base, cols, names = None, [], []
    for d in folders:
        files = fold_files(d, folds)
        if files is None:
            print(f"skipped {d}: not one *_fold<k>_*val.csv per fold")
            continue
        parts = []
        for k, f in enumerate(files):
            parts.append(pd.read_csv(f).sort_values("image_id").assign(fold=k))
        df = pd.concat(parts, ignore_index=True)
        df = df[df["eval_ok"] == 1].reset_index(drop=True)
        if base is None:
            base = df[KEYS + ["fold"]]
        elif not df[KEYS + ["fold"]].equals(base):
            print(f"skipped {d}: not the same validation photographs and folds as {folders[0].name}")
            continue
        cols.append(df["pred"].to_numpy())
        names.append(d.name)
    if base is None:
        sys.exit("no model folders with four fold files")
    return base, np.column_stack(cols), names


def rmse(p: np.ndarray, y: np.ndarray) -> float:
    return float(np.sqrt(np.mean((p - y) ** 2)))


def main() -> int:
    ap = argparse.ArgumentParser(description="Equal-weight ensemble search over trained models, with a nested score")
    ap.add_argument("model_dirs", nargs="*", help="model folders with four *_fold<k>_*_val.csv files each")
    ap.add_argument("--root", help="use every subfolder of this folder that has four fold files (ensemble* left out)")
    ap.add_argument("--max-size", type=int, default=5, help="the largest combination tried")
    ap.add_argument("--baseline", help="comma-separated folder names of the ensemble to compare with")
    ap.add_argument("--top", type=int, default=15, help="how many of the best combinations to list")
    ap.add_argument("--folds", type=int, default=4)
    ap.add_argument("--weights-from", default=None, help="label_shift.json: also the test-like score (band weights)")
    ap.add_argument("--save", default=None, help="a JSON file for the results (names and scores)")
    a = ap.parse_args()

    folders = [Path(d) for d in a.model_dirs]
    if a.root:
        folders += [d for d in sorted(Path(a.root).iterdir())
                    if d.is_dir() and not d.name.startswith("ensemble") and fold_files(d, a.folds)]
    if not folders:
        sys.exit("no model folders given")
    df, P, names = load(folders, a.folds)
    y, fold = df["usability"].to_numpy(), df["fold"].to_numpy()
    has_all = {n: any(d.glob("*_foldall_*.pt")) for d in folders for n in [d.name] if n in names}
    w = max(len(n) for n in names)

    def fold_line(p: np.ndarray) -> str:
        return " / ".join(f"{rmse(p[fold == k], y[fold == k]):.4f}" for k in range(a.folds))

    tw = None                                       # test-like weights per photograph, summing to 1
    if a.weights_from:
        ls = json.loads(Path(a.weights_from).read_text(encoding="utf-8"))
        edges, bw = np.asarray(ls["band_edges"]), np.asarray(ls["band_weights"])
        tw = bw[np.clip(np.searchsorted(edges, y, side="right") - 1, 0, len(bw) - 1)]
        tw = tw / tw.sum()

    def tl_value(p: np.ndarray) -> float | None:
        return float(np.sqrt(np.sum(tw * (p - y) ** 2))) if tw is not None else None

    def tl(p: np.ndarray) -> str:
        return f"  test-like {tl_value(p):.4f}" if tw is not None else ""

    def entry(c, p: np.ndarray) -> dict:
        return {"models": [names[j] for j in c], "oof": rmse(p, y), "test_like": tl_value(p)}

    saved: dict = {"models": names}

    print(f"{len(names)} models, {len(y)} photographs (eval_ok)\n")
    print(f"{'model':<{w}}  {'out-of-fold':>11}  folds                              all-data checkpoint")
    for j in np.argsort([rmse(P[:, j], y) for j in range(len(names))]):
        print(f"{names[j]:<{w}}  {rmse(P[:, j], y):>11.4f}  {fold_line(P[:, j])}  {'yes' if has_all[names[j]] else 'no'}")

    combos = [c for r in range(1, min(a.max_size, len(names)) + 1) for c in itertools.combinations(range(len(names)), r)]
    preds = np.stack([P[:, list(c)].mean(axis=1) for c in combos])           # combinations x photographs
    sq = (preds - y) ** 2
    score = np.sqrt(sq.mean(axis=1))

    def label(c) -> str:
        return " + ".join(names[j] for j in c)

    base = None
    if a.baseline:
        want = a.baseline.split(",")
        missing = [n for n in want if n not in names]
        if missing:
            sys.exit(f"--baseline: {missing} not among the models")
        base = tuple(sorted(names.index(n) for n in want))
        bp = P[:, list(base)].mean(axis=1)
        print(f"\nbaseline ({len(base)} models): {rmse(bp, y):.4f}   folds {fold_line(bp)}{tl(bp)}")
        saved["baseline"] = entry(base, bp)

    print(f"\nthe {a.top} best of {len(combos)} combinations (all folds; flattered by the search):")
    for i in np.argsort(score)[:a.top]:
        print(f"  {score[i]:.4f}  {fold_line(preds[i])}{tl(preds[i])}  {label(combos[i])}"
              + ("" if all(has_all[names[j]] for j in combos[i]) else "   [needs all-data runs]"))
    print("\nthe best of each size:")
    for r in range(1, min(a.max_size, len(names)) + 1):
        idx = [i for i, c in enumerate(combos) if len(c) == r]
        i = idx[int(np.argmin(score[idx]))]
        print(f"  {r}: {score[i]:.4f}{tl(preds[i])}  {label(combos[i])}")
        saved.setdefault("best_by_size", []).append(entry(combos[i], preds[i]))
    i = int(np.argmin(score))
    saved["best"] = entry(combos[i], preds[i])

    # nested: each fold's combination chosen on the other folds only
    print("\nnested (chosen on the other three folds, scored on the fold left out):")
    nested = np.empty_like(y)
    for k in range(a.folds):
        out = fold == k
        i = int(np.argmin(sq[:, ~out].mean(axis=1)))
        nested[out] = preds[i, out]
        print(f"  fold {k}: {rmse(preds[i, out], y[out]):.4f}  {label(combos[i])}")
        saved.setdefault("nested_choices", []).append([names[j] for j in combos[i]])
    print(f"  out-of-fold {rmse(nested, y):.4f}   folds {fold_line(nested)}{tl(nested)}"
          + (f"   (baseline {rmse(bp, y):.4f})" if base else ""))
    saved["nested"] = {"oof": rmse(nested, y), "test_like": tl_value(nested)}
    if a.save:
        Path(a.save).parent.mkdir(parents=True, exist_ok=True)
        Path(a.save).write_text(json.dumps(saved, indent=2), encoding="utf-8")
        print(f"-> {a.save}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
