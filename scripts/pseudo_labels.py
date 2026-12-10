#!/usr/bin/env python3
"""Plan P5-1: the teacher's predictions for the test photographs, fold by fold, for pseudo-labelling.

    python scripts/pseudo_labels.py models/convnext_tiny_768_aug models/convnext_tiny_1024x768_aug \\
        models/convnext_small_768 models/convnext_tiny_in22k_768_aug models/convnext_tiny_768_aug_bce \\
        --out models/pseudo_x5

The teacher is an ensemble: the model folders given, averaged with equal
weights as src.predict does, each with the test-time augmentation its config
asks for. For every fold k it uses the folders' fold k checkpoints only
(models that never saw fold k's photographs), so a student validated on
fold k cannot learn fold k's labels through its teacher. For the all-data
student it uses the folders' all-data checkpoints (`--folds` to choose).

Writes to --out, one row per test photograph:
  pseudo_fold<k>.csv     image_id, usability (the members' mean), sd (their spread), one column per member
  pseudo_foldall.csv     the same from the all-data checkpoints
These are also the "test predictions of the fold models" that
scripts/label_shift.py --test-predictions reads to estimate the test's
label distribution (plan P5-2). Every photograph is predicted on its own.
About 10 minutes of L4 per fold for five members.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data import make_dataset, photo_path, test_table  # noqa: E402
from src.evaluate import predict, tta_of  # noqa: E402
from src.model import load_checkpoint  # noqa: E402


def checkpoint(folder: Path, fold: str) -> Path:
    found = sorted(folder.glob(f"*_fold{fold}_seed*.pt"))
    if len(found) != 1:
        raise SystemExit(f"expected one *_fold{fold}_seed*.pt in {folder}, found {[p.name for p in found]}")
    return found[0]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("folders", nargs="+", help="the teacher's model folders")
    ap.add_argument("--out", required=True)
    ap.add_argument("--folds", default="0,1,2,3,all", help="which checkpoints: fold numbers and/or all")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    folders = [Path(f) for f in a.folders]
    names = [f.name for f in folders]
    if len(set(names)) != len(names):
        raise SystemExit("two folders with the same name")
    for fold in a.folds.split(","):
        ckpts = [checkpoint(f, fold) for f in folders]           # all found before any GPU time
        table, cols = None, {}
        for name, ck in zip(names, ckpts, strict=True):
            model, cfg = load_checkpoint(ck)
            sub = test_table(cfg)
            missing = [p for p in (photo_path(cfg, "test", i) for i in sub["image_id"]) if not p.exists()]
            if missing:
                raise SystemExit(f"{len(missing)} test photographs are not resized yet; run python -m src.prepare first")
            dl = DataLoader(make_dataset(cfg, "test", sub["image_id"]), batch_size=a.batch_size, num_workers=a.workers)
            cols[name] = predict(model, dl, cfg["train"]["amp"], tta_of(cfg))
            table = sub[["image_id"]] if table is None else table
            print(f"fold {fold}  {name}: {ck.name}, mean {cols[name].mean():.4f}, sd {cols[name].std():.4f}", flush=True)
        m = np.column_stack([cols[n] for n in names])
        df = table.assign(usability=np.clip(m.mean(1), 0, 1), sd=m.std(1), **{n: cols[n] for n in names})
        df.to_csv(out / f"pseudo_fold{fold}.csv", index=False)
        print(f"-> {out / f'pseudo_fold{fold}.csv'}: mean {df['usability'].mean():.4f}, "
              f"members' sd median {df['sd'].median():.4f}\n", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
