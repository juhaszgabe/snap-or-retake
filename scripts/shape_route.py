#!/usr/bin/env python3
"""A submission routed by each test photograph's own orientation: landscape ones from one set of predictions, portrait ones from another.

    python scripts/shape_route.py --landscape submissions/rot90_all.csv \\
        --portrait submissions/ens6_lwb_pl_all.csv:6 submissions/rot90_all.csv:1 \\
        --out submissions/shape_rot7_all.csv

Each input is a submission CSV (image_id, usability) written by src.predict.
--landscape files are averaged with equal weights; --portrait files are
averaged with the weights after the colon (default 1), so a file that is the
mean of six checkpoints can count as six. A photograph is landscape when its
raw JPEG is wider than tall (the file header, as scripts/subgroups.py reads
it). The rule depends only on the photograph itself: one image in, one
prediction out.

`--val` does the same with out-of-fold files instead: each argument is a
folder with four *_fold<k>_*val.csv files (a model or an ensemble written by
scripts/ensemble_val.py), the orientation is read from the training
photographs, and the routed fold files are written to --out as a folder, so
that the scores and scripts/subgroups.py read them like any ensemble.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image


def landscape(folder: Path) -> pd.Series:
    """True for every photograph in `folder` whose raw JPEG is wider than tall, by image_id."""
    out = {}
    for f in sorted(folder.glob("*.jpg")):
        with Image.open(f) as im:
            w, h = im.size
        out[f.stem] = w > h
    if not out:
        sys.exit(f"no photographs in {folder}")
    return pd.Series(out)


def weighted(arg: str) -> tuple[str, float]:
    path, _, w = arg.partition(":")
    return path, float(w) if w else 1.0


def mix(frames: list[tuple[pd.Series, float]]) -> pd.Series:
    return sum(s * w for s, w in frames) / sum(w for _, w in frames)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--landscape", nargs="+", required=True, help="predictions for landscape photographs (averaged)")
    ap.add_argument("--portrait", nargs="+", required=True, help="predictions for portrait photographs, path[:weight]")
    ap.add_argument("--out", required=True)
    ap.add_argument("--raw", default="data/raw", help="train/ and test/ with the original photographs")
    ap.add_argument("--val", action="store_true", help="out-of-fold folders instead of submission files")
    a = ap.parse_args()
    land_args = [(p, 1.0) for p in a.landscape]
    port_args = [weighted(p) for p in a.portrait]

    if not a.val:
        def read(p):
            return pd.read_csv(p).set_index("image_id")["usability"]
        base = read(port_args[0][0])
        L = mix([(read(p).reindex(base.index), w) for p, w in land_args])
        P = mix([(read(p).reindex(base.index), w) for p, w in port_args])
        is_land = landscape(Path(a.raw) / "test").reindex(base.index)
        if is_land.isna().any() or L.isna().any() or P.isna().any():
            sys.exit("the inputs and the test photographs do not hold the same image_ids")
        sub = P.where(~is_land.astype(bool), L).clip(0, 1).round(5)
        out = Path(a.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        sub.rename("usability").reset_index().to_csv(out, index=False)
        print(f"{len(sub)} rows, {int(is_land.sum())} landscape -> {out}")
        return

    is_land = landscape(Path(a.raw) / "train")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for k in range(4):
        def read(folder):
            f = sorted(Path(folder).glob(f"*_fold{k}_*val.csv"))
            if len(f) != 1:
                sys.exit(f"{folder}: expected one fold {k} file, found {len(f)}")
            return pd.read_csv(f[0])
        base = read(port_args[0][0])
        ids = base["image_id"]
        def pred(folder):
            return read(folder).set_index("image_id")["pred"].reindex(ids).to_numpy()
        L = mix([(pred(p), w) for p, w in land_args])
        P = mix([(pred(p), w) for p, w in port_args])
        land = is_land.reindex(ids).to_numpy()
        if pd.isna(land).any() or np.isnan(L).any() or np.isnan(P).any():
            sys.exit(f"fold {k}: the folders and the training photographs do not hold the same image_ids")
        base.assign(pred=np.where(land.astype(bool), L, P)).to_csv(out / f"ensemble_fold{k}_val.csv", index=False)
    print(f"4 routed fold files -> {out}")


if __name__ == "__main__":
    main()
