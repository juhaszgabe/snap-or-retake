"""Predict the test photographs and write a submission.

    python -m src.predict models/reference/smallcnn_768_foldall_seed42.pt
    python -m src.predict a.pt b.pt c.pt --out submissions/ensemble.csv
    python -m src.predict a.pt --tta      # flip TTA for a checkpoint whose config does not ask for it

With several checkpoints the predictions are averaged. Test-time
augmentation is used as the checkpoint's config says (`predict: tta:` true
for flip TTA, 4 for four views); --tta gives every checkpoint at least flip
TTA. Every photograph is
predicted on its own; nothing about one test image influences another (rule
"one image in, one prediction out").
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from torch.utils.data import DataLoader

from src.data import TARGET, make_dataset, photo_path, test_table
from src.evaluate import predict, tta_of, views_name
from src.model import load_checkpoint


def main() -> None:
    ap = argparse.ArgumentParser(description="Write a submission from one or more checkpoints")
    ap.add_argument("checkpoints", nargs="+")
    ap.add_argument("--out", default="submissions/reference.csv")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--tta", action="store_true", help="at least flip TTA, even if a checkpoint's config does not ask for it")
    a = ap.parse_args()

    preds, sub = [], None
    for ck in a.checkpoints:
        model, cfg = load_checkpoint(ck)
        sub = test_table(cfg)
        paths = [photo_path(cfg, "test", i) for i in sub["image_id"]]
        missing = [p for p in paths if not p.exists()]
        if missing:
            raise SystemExit(f"{len(missing)} test photographs are not resized yet; "
                             f"run python -m src.prepare first")
        dl = DataLoader(make_dataset(cfg, "test", sub["image_id"]),
                        batch_size=a.batch_size, num_workers=a.workers)
        tta = max(2, tta_of(cfg)) if a.tta else tta_of(cfg)
        preds.append(predict(model, dl, cfg["train"]["amp"], tta))
        print(f"{ck}: mean {preds[-1].mean():.4f}, sd {preds[-1].std():.4f}"
              f"{', ' + views_name(tta) if tta > 1 else ''}")

    sub[TARGET] = np.clip(np.mean(preds, axis=0), 0, 1).round(5)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    sub.to_csv(out, index=False)
    print(f"{len(sub)} rows -> {out}")


if __name__ == "__main__":
    main()
