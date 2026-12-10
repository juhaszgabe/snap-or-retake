"""Train lab 4's network to predict usability.

    python -m src.train --fold 0      # train on folds 1-3, report RMSE on fold 0
    python -m src.train --fold all    # train on every photograph: the model you submit

A fold run writes its checkpoint and its validation predictions; the `all` run
writes only the checkpoint, since nothing is left to validate on. Both use the
same number of epochs, the one in the config, so what you measured on a fold is
what you get from the final run. Each run prints the line to put in your notes.

What one run does, in order:
  1. reads the config and fixes the random seed,
  2. reads train.csv and deals the photographs into folds by `group_strict`,
  3. builds the data loaders from the resized copies that prepare.py wrote,
  4. builds the network and measures the pixel statistics it standardises with,
  5. trains for a fixed number of epochs with AdamW and a warm-up-cosine schedule,
  6. saves the checkpoint, the per-epoch log and (fold runs only) the
     validation predictions.
Every run is also logged to Weights & Biases (src/tracking.py); WANDB_MODE=disabled
in .env turns that off.

This file only puts the pieces together, each in a file of its own:
  src/config.py    the config, the seed, the device, mixed precision
  src/data.py      the tables, the folds, the images, the augmentation
  src/model.py     the network
  src/loss.py      the loss, and how the network's output becomes a prediction
  src/optim.py     the parameter groups and the learning-rate schedule
  src/evaluate.py  predictions for a loader, and the RMSE
"""
from __future__ import annotations

import argparse
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from src import tracking
from src.config import autocast, device, load_config, seed_everything
from src.data import (TARGET, Weighted, assign_folds, make_dataset, page_subset, pseudo_table, run_tag,
                      train_table, worker_init)
from src.evaluate import predict, rmse, tta_of
from src.loss import label_weights, loss_fn, to_prediction
from src.model import build_model, init_backbone
from src.optim import lr_at, param_groups


def pixel_stats(ds, n: int = 200) -> tuple[float, float]:
    """Mean and standard deviation of the pixels of up to `n` training photographs.

    The photographs are spread evenly over the table, not the first `n`, which
    would all come from the same few photographers. The letterbox's grey border
    is included, as it is in every image the network sees.
    """
    idx = np.linspace(0, len(ds) - 1, min(n, len(ds))).astype(int)
    x = torch.stack([ds[i][0] for i in idx])
    return float(x.mean()), float(x.std())


def main() -> None:
    ap = argparse.ArgumentParser(description="Train the reference model")
    ap.add_argument("--fold", required=True, help="a fold number to validate on, or 'all'")
    ap.add_argument("--config", default=None)
    ap.add_argument("--seed", type=int, default=None, help="overrides the config's seed")
    ap.add_argument("--out", default="models/reference")
    ap.add_argument("--t4", action="store_true",
                    help="for a 16 GB GPU without bfloat16 (Colab's T4): float16 with loss scaling, and the "
                         "batch in 2 micro-batches; the same training otherwise")
    a = ap.parse_args()

    # --- 1. Config and seed. Every number that changes the result comes from
    # the config; --seed exists only to measure how much the score moves
    # between seeds (a rerun with another seed is not an experiment step).
    cfg = load_config(a.config) if a.config else load_config()
    if a.seed is not None:
        cfg["seed"] = a.seed
    t = cfg["train"]
    if a.t4:                                        # not part of the experiment: how it runs, not what it learns
        t["micro_batches"] = max(2, t.get("micro_batches", 1))
        t["fp16"] = True
    # The run's name ends up in every file it writes; keep it unique if you
    # change something that is not in it (or pass another --out).
    frac_tag = f"_pages{round(100 * cfg['data']['train_fraction'])}" if cfg["data"].get("train_fraction", 1) < 1 else ""
    name = f"{cfg['model'].get('name', 'smallcnn')}_{run_tag(cfg)}{frac_tag}_fold{a.fold}_seed{cfg['seed']}"
    # Weights & Biases, before the seed is set: whatever the logging does, it
    # cannot change a random number the training draws. The --out folder is
    # the group, so the four fold runs of one experiment sit together.
    tracking.start({**cfg, "fold": a.fold, "out": a.out}, name, group=Path(a.out).name,
                   job_type="all" if a.fold == "all" else "fold")
    seed_everything(cfg["seed"])

    # --- 2. Folds. Every unit of `group_strict` lands whole in one fold, so no
    # page and no layout is on both sides of the split. The assignment is
    # deterministic: the same train.csv gives the same folds on every machine,
    # which is what makes fold scores comparable between your runs.
    df = train_table(cfg)
    df["fold"] = assign_folds(df, cfg["split"]["column"], cfg["split"]["n_folds"])
    if a.fold == "all":
        tr, va = df, df.iloc[:0]                    # everything trains, nothing validates
    else:
        k = int(a.fold)
        tr, va = df[df["fold"] != k], df[df["fold"] == k]
    # `data.train_fraction` (plan E1, label efficiency): only that fraction of the training
    # pages, drawn within each family by the seed; the validation fold stays whole.
    frac = float(cfg["data"].get("train_fraction", 1.0))
    if frac < 1:
        n_pages = tr["page_id"].nunique()
        tr = page_subset(tr, frac, cfg["seed"])
        print(f"train_fraction {frac}: {tr['page_id'].nunique()} of {n_pages} training pages")
    print(f"{name}: {len(tr)} training photographs, {len(va)} validation")

    # Loss weights, one per training row (None: all equal, the loader as before).
    # `train.label_weights` (src/loss.py): the labelled photographs weighted towards
    # the test's label distribution. `data.pseudo` (plan P5-1): the test photographs
    # appended with their teacher's prediction as the target and a lower weight;
    # they come from the test set already, so no label weight applies to them.
    weights, splits = None, ["train"] * len(tr)
    if t.get("label_weights"):
        weights, desc = label_weights(tr[TARGET].to_numpy(), t["label_weights"])
        print(f"label_weights: {desc}")
    if cfg["data"].get("pseudo"):
        ps = pseudo_table(cfg, a.fold)
        weights = np.concatenate([np.ones(len(tr)) if weights is None else weights, ps["weight"].to_numpy()])
        splits += ["test"] * len(ps)
        print(f"pseudo-labels: {len(ps)} test photographs from {cfg['data']['pseudo']['dir']}, "
              f"targets mean {ps[TARGET].mean():.3f}, weights {ps['weight'].min():.2f}-{ps['weight'].max():.2f} "
              f"(sum {ps['weight'].sum():.0f} against {len(tr)} training photographs)")
        rows = pd.concat([tr[["image_id", TARGET]], ps[["image_id", TARGET]]], ignore_index=True)
    else:
        rows = tr

    # --- 3. Data loaders. They read the 1024 px copies written by prepare.py
    # (run it first) and letterbox them to image_size (a grey square, or a
    # [height, width] rectangle with landscape photographs turned). Only the
    # training loader augments and shuffles; it also drops the last, smaller
    # batch, so that every step's gradient is averaged over the same number of
    # photographs. The generator seeds the shuffling, worker_init the
    # augmentation in each worker process.
    def loader(rows, augment, split="train", w=None):
        # whole letterboxed photographs, or bags of full-resolution crops with data.crops
        ds = make_dataset(cfg, split, rows["image_id"], rows[TARGET], augment=augment)
        if w is not None:
            ds = Weighted(ds, w)
        g = torch.Generator().manual_seed(cfg["seed"])
        return DataLoader(ds, batch_size=t["batch_size"], shuffle=augment, drop_last=augment,
                          num_workers=t["num_workers"], pin_memory=True, generator=g,
                          worker_init_fn=worker_init, persistent_workers=t["num_workers"] > 0)

    train_dl = loader(rows, augment=True, split=splits, w=weights)
    val_dl = loader(va, augment=False) if len(va) else None

    # --- 4. The network. `prior` sets the output bias so that the untrained
    # network already predicts the training mean. The input statistics are
    # measured on the training photographs of this run only (never on the
    # validation fold) and stored inside the model, so they travel with the
    # checkpoint and predict.py applies exactly the same standardisation.
    dev = device()
    model = build_model(cfg, prior=float(tr[TARGET].mean()))
    if cfg["model"].get("init_from"):               # trunk and tail from src/pretrain.py; the head starts afresh
        n = init_backbone(model, cfg["model"]["init_from"])
        print(f"{n} tensors of the trunk and tail from {cfg['model']['init_from']}")
    if hasattr(model, "in_mean"):                   # a pretrained network brings its own statistics
        mean, std = pixel_stats(make_dataset(cfg, "train", tr["image_id"]))
        model.in_mean.fill_(mean)
        model.in_std.fill_(std)
    model.to(dev)

    # --- 5. Optimiser and schedule. AdamW with decoupled weight decay; every
    # parameter group carries its own learning rate (the head at lr, a
    # pretrained backbone at lr * backbone_lr; 1.0 when the config has none).
    # The scheduler is stepped after every batch, so `total` counts batches.
    groups = param_groups(model, t["weight_decay"], t["lr"], t.get("backbone_lr", 1.0),
                          t.get("decay_layer_scale", True))
    opt = torch.optim.AdamW(groups, lr=t["lr"])
    total = t["epochs"] * len(train_dl)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: lr_at(s, total, t["warmup"]))
    kind = t.get("loss", "mse")                     # mse | bce (src/loss.py)
    # --t4: float16 autocast where the GPU has no bfloat16, with a gradient scaler
    # (float16 underflows small gradients without one). Disabled, the scaler
    # passes everything through unchanged: the same steps as without it.
    fp16 = bool(t.get("fp16")) and dev.type == "cuda" and not torch.cuda.is_bf16_supported() and t["amp"]
    scaler = torch.amp.GradScaler("cuda", enabled=fp16)
    if fp16:
        print("float16 with loss scaling (no bfloat16 on this GPU)")

    # `ema` (a decay such as 0.995) keeps an exponential moving average of the
    # weights, updated after every optimiser step: with 0.995 it averages
    # roughly the last 200 steps, about two epochs. The average, not the last
    # weights, is what is validated and saved, so the result depends less on
    # where the last few batches happened to leave the weights. Buffers
    # (BatchNorm's statistics) are averaged with them.
    ema = None
    if t.get("ema"):
        from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn
        ema = AveragedModel(model, multi_avg_fn=get_ema_multi_avg_fn(float(t["ema"])), use_buffers=True)
    final = (lambda: ema.module) if ema is not None else (lambda: model)

    # micro_batches > 1 sends every batch through the network in that many
    # pieces and adds up their gradients before the one optimiser step: the
    # same step in less GPU memory. Each piece's loss is weighted by its share
    # of the batch, so the sum is the batch's mean loss and its gradient.
    # Only BatchNorm sees the difference (its statistics come from each piece).
    parts = t.get("micro_batches", 1)
    log = []
    for epoch in range(1, t["epochs"] + 1):
        model.train()                               # BatchNorm uses batch statistics
        start, losses = time.time(), []
        for batch in train_dl:
            x, y = batch[0].to(dev, non_blocking=True), batch[1].to(dev, non_blocking=True)
            w = batch[2].to(dev, non_blocking=True) if len(batch) == 3 else None
            opt.zero_grad(set_to_none=True)
            loss = 0.0                              # the batch's MSE, whatever the training loss
            ws = w.chunk(parts) if w is not None else [None] * parts
            for xs, ys, wt in zip(x.chunk(parts), y.chunk(parts), ws, strict=True):
                # The forward pass in bfloat16 where the GPU supports it (faster,
                # half the memory); the loss in full precision.
                with autocast(dev, t["amp"], fp16=fp16):
                    logit = model(xs)
                # The loss of the config (src/loss.py) on the logit: MSE on its
                # sigmoid, the square of the metric, or cross-entropy against the soft label;
                # each photograph's loss times its weight, when there are weights.
                share = len(xs) / len(x)
                scaler.scale(loss_fn(logit, ys, kind, wt) * share).backward()
                with torch.no_grad():
                    loss += float(((to_prediction(logit) - ys) ** 2).mean()) * share
            # Clipping the gradient norm at 1 stops a single bad batch from
            # making a huge step; in a normal step it does nothing.
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            if ema is not None:
                ema.update_parameters(model)
            losses.append(loss)
        # train_rmse is measured on augmented photographs while the weights were
        # still changing, so it is only a rough guide; val_rmse (fold runs) is
        # computed after the epoch on every photograph of the held-out fold,
        # with the averaged weights when `ema` is on.
        row = {"epoch": epoch, "train_rmse": math.sqrt(np.mean(losses)),
               "seconds": round(time.time() - start)}
        if val_dl is not None:
            row["val_rmse"] = rmse(va[TARGET], predict(final(), val_dl, t["amp"], tta_of(cfg)))
        log.append(row)
        tracking.log({**row, "lr": sched.get_last_lr()[0]})
        print("  " + "  ".join(f"{k} {v:.4f}" if isinstance(v, float) else f"{k} {v}"
                               for k, v in row.items()), flush=True)

    # --- 6. Outputs. The model after the last epoch is kept, never the epoch
    # with the best validation score: picking the best epoch on the fold you
    # report would flatter the score, and the `all` run has no fold to pick on.
    # The config goes into the checkpoint, so predict.py rebuilds the same
    # network and image size from the checkpoint alone.
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    torch.save({"config": cfg, "state_dict": final().state_dict(), "fold": a.fold},
               out / f"{name}.pt")
    pd.DataFrame(log).to_csv(out / f"{name}_log.csv", index=False)
    summary = {}
    if val_dl is not None:
        # One row per validation photograph: label, prediction and the columns
        # you need for error analysis. Pool the four folds' files for the
        # out-of-fold RMSE in EXPERIMENTS.md.
        p = predict(final(), val_dl, t["amp"], tta_of(cfg))
        res = va[["image_id", TARGET, "eval_ok", "family"]].assign(pred=p)
        res.to_csv(out / f"{name}_val.csv", index=False)
        # The reported score leaves out the 47 photographs with eval_ok = 0,
        # uploaded heavily downscaled (fine for training, not for measuring;
        # lab 3). The per-epoch val_rmse above counts them all, so the two
        # differ slightly.
        ok = res["eval_ok"] == 1
        summary = {"val_rmse_eval_ok": rmse(res.loc[ok, TARGET], res.loc[ok, "pred"]), "n_eval_ok": int(ok.sum())}
        print(f"{name}: validation RMSE {summary['val_rmse_eval_ok']:.4f} "
              f"on {summary['n_eval_ok']} photographs (eval_ok)")
    tracking.finish(summary)
    print(f"-> {out / (name + '.pt')}")


if __name__ == "__main__":
    main()
