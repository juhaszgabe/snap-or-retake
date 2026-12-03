#!/usr/bin/env python3
"""Predict the validation folds again from saved fold checkpoints, for a change that needs no training.

    python scripts/rescore.py models/convnext_tiny_768 --config configs/convnext_tiny_768_tta.yaml --out models/convnext_tiny_768_tta
    python scripts/oof.py models/convnext_tiny_768_tta

A change to how predictions are made, such as test-time augmentation, leaves
the trained weights as they are, so it is measured on the checkpoints you
already have: every fold checkpoint predicts its own validation fold, as
train.py did at the end of its run, with the `predict:` settings of --config.

The config must describe the checkpoints: apart from its `predict:` section,
the W&B project and the number of loader workers, it has to equal the config
they were trained with, or the script stops and names the differences. That
keeps the config column of EXPERIMENTS.md true. With the config the
checkpoints were trained with, this reproduces train.py's *_val.csv files.

Writes one *_val.csv per fold into --out, in train.py's format, for oof.py.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from src.config import load_config
from src.data import TARGET, Photos, assign_folds, cache_path, train_table
from src.evaluate import predict, rmse, tta_of
from src.model import build_model

# settings that may differ from the checkpoints' config: they do not change the trained weights
IGNORED = {("predict",), ("wandb",), ("train", "num_workers")}


def differences(a, b, path: tuple = ()) -> list[str]:
    """The settings in which two configs differ, as dotted names; the IGNORED ones are skipped."""
    if path in IGNORED:
        return []
    if isinstance(a, dict) and isinstance(b, dict):
        return [d for k in sorted(set(a) | set(b)) for d in differences(a.get(k), b.get(k), path + (k,))]
    return [] if a == b else [".".join(map(str, path))]


def main() -> int:
    ap = argparse.ArgumentParser(description="Predict the validation folds again from fold checkpoints")
    ap.add_argument("model_dir", help="the folder with the *_fold<k>_*.pt checkpoints")
    ap.add_argument("--config", required=True, help="the config of this step: the checkpoints' config plus its predict: settings")
    ap.add_argument("--out", required=True, help="the folder for the *_val.csv files")
    a = ap.parse_args()

    cfg = load_config(a.config)
    ckpts = sorted(Path(a.model_dir).glob("*_fold[0-9]_*.pt"))
    if not ckpts:
        sys.exit(f"no fold checkpoints (*_fold<k>_*.pt) in {a.model_dir}")
    tta = tta_of(cfg)
    d, t = cfg["data"], cfg["train"]
    df = train_table(cfg)
    df["fold"] = assign_folds(df, cfg["split"]["column"], cfg["split"]["n_folds"])
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    for path in ckpts:
        ck = torch.load(path, map_location="cpu", weights_only=False)
        diff = differences(cfg, ck["config"])
        if diff:
            sys.exit(f"{a.config} does not describe {path.name}: they differ in {', '.join(diff)}")
        k = int(ck["fold"])
        va = df[df["fold"] == k]
        model = build_model(ck["config"], pretrained=False)   # every weight comes from the checkpoint
        model.load_state_dict(ck["state_dict"])
        ds = Photos([cache_path(cfg, "train", i) for i in va["image_id"]], va[TARGET], size=d["image_size"])
        dl = DataLoader(ds, batch_size=t["batch_size"], num_workers=t["num_workers"], pin_memory=True)
        p = predict(model, dl, t["amp"], tta)
        res = va[["image_id", TARGET, "eval_ok", "family"]].assign(pred=p)
        res.to_csv(out / f"{path.stem}_val.csv", index=False)
        ok = res["eval_ok"] == 1
        print(f"{path.stem}: fold {k}{', flip TTA' if tta else ''}: RMSE "
              f"{rmse(res.loc[ok, TARGET], res.loc[ok, 'pred']):.4f} on {int(ok.sum())} photographs (eval_ok)")
    print(f"-> {out}; pool the folds with: python scripts/oof.py {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
