"""Self-supervised pretraining: which of two copies of a photograph is more degraded (plan N1).

    python -m src.pretrain --config configs/pretrain_rank_768.yaml --out models/pretrain_rank_768

Before the usual training on the labels, the network learns to rank: from one
photograph it gets two copies, damaged by the same kind of degradation
(src/degrade.py: blur, motion, lost resolution, JPEG, noise, fading) at two
strengths, or the original against one damaged copy, and it must score the
less damaged copy higher. The order of such a pair is certain without any
label, so the pretext can use every photograph: the training photographs and
the test photographs alike (the rules allow pretraining on the test images
without labels). It learns to measure what makes OCR fail, on 3469
photographs and every strength of damage, and on the test set's rooms and
phones, instead of on 60 labelled pages only. This is RankIQA's recipe
(Liu, van de Weijer and Bagdanov, ICCV 2017) for image quality with few labels.

No label is read for training. At the end, as a check of whether the pretext
learned anything about readability, the network scores every original
training photograph, and the rank correlation of the scores with the labels
is printed (by fold and within pages); that is the go / no-go before any fine-tuning.
With `pretrain.check_every` (or --check-every) the same check also runs before
the first epoch and after every that many epochs, and goes into the log: the
curve of plan E1.

The checkpoint holds the whole network (trunk, tail, head). Training on the
labels starts from its trunk and tail (the config's `model.init_from`,
src/model.py, init_backbone); the head starts afresh there, as it always does.
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from src import tracking
from src.config import autocast, device, load_config, seed_everything
from src.data import (GREY, TARGET, Photos, assign_folds, cache_path, canvas, fit, jitter, place,
                      size_tag, test_table, train_table, worker_init)
from src.degrade import KINDS, degrade
from src.evaluate import predict
from src.model import build_model
from src.optim import lr_at, param_groups


class RankPairs(Dataset):
    """Pairs (2, 1, height, width) of one photograph: index 0 the less degraded copy, 1 the more degraded.

    The photograph is fitted as for training (src/data.py, fit), changed by
    the photometric augmentation (`aug`, the same for both copies: light is
    not what is ranked), then each copy is degraded, placed on the canvas,
    and both are mirrored and shifted alike. So the two copies differ only in
    the degradation, and the order is the only thing to learn from a pair.

    `kinds` are the degradations to draw from; `min_gap` the smallest
    difference of strength in a pair (closer pairs are too hard to call even
    for a reader); with probability `p_original` the less degraded copy is the
    photograph itself.
    """

    def __init__(self, paths, size=768, kinds=KINDS, min_gap: float = 0.15, p_original: float = 0.3,
                 max_shift: int = 16, aug: dict | None = None):
        self.paths, self.size = list(paths), canvas(size)
        self.kinds, self.min_gap, self.p_original = list(kinds), float(min_gap), float(p_original)
        self.max_shift, self.aug = max_shift, aug
        bad = sorted(set(self.kinds) - set(KINDS))
        if bad:
            raise ValueError(f"unknown degradations {bad}; choose from {KINDS}")

    def __len__(self) -> int:
        return len(self.paths)

    def strengths(self) -> tuple[float, float]:
        g = self.min_gap
        if np.random.rand() < self.p_original:
            return 0.0, float(np.random.uniform(g, 1.0))
        lo = float(np.random.uniform(0.0, 1.0 - g))
        return lo, float(np.random.uniform(lo + g, 1.0))

    def __getitem__(self, i: int):
        im = fit(self.paths[i], self.size)
        if self.aug:
            im = jitter(im, self.aug)
        kind = self.kinds[np.random.randint(len(self.kinds))]
        s1, s2 = self.strengths()
        # One seed for both copies, so they share the random parts of the damage (the streak's angle,
        # the noise pattern) and differ only in strength; drawn from the worker's seeded stream.
        seed = np.random.randint(2**31)
        pair = [place(degrade(im, kind, s, np.random.default_rng(seed)), self.size) for s in (s1, s2)]
        flip = np.random.rand() < 0.5
        s = self.max_shift
        dy, dx = np.random.randint(0, 2 * s + 1, size=2) if s else (0, 0)
        out = []
        for x in pair:
            if flip:
                x = x[:, ::-1]
            if s:
                x = np.pad(x, s, constant_values=GREY)[dy:dy + self.size[0], dx:dx + self.size[1]]
            out.append(np.ascontiguousarray(x))
        x = torch.from_numpy(np.stack(out)[:, None]).float().div_(255)
        return x, torch.tensor(KINDS.index(kind))


def rank_loss(scores: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """RankNet's logistic loss on (pairs, 2) scores, column 0 the copy that should score higher; and the pairs ordered right."""
    d = scores[:, 0].float() - scores[:, 1].float()
    return F.softplus(-d).mean(), (d > 0).float()


def readability_check(model, cfg: dict, p: dict, amp: bool, limit: int | None = None) -> tuple[dict, pd.DataFrame]:
    """The pretrained network's scores of the original training photographs against their labels (Spearman)."""
    df = train_table(cfg)
    df["fold"] = assign_folds(df, cfg["split"]["column"], cfg["split"]["n_folds"])
    if limit:                                       # a short test: photographs spread over the table
        df = df.iloc[np.linspace(0, len(df) - 1, limit).astype(int)].reset_index(drop=True)
    ds = Photos([cache_path(cfg, "train", i) for i in df["image_id"]], size=cfg["data"]["image_size"])
    # A generator of its own: the loader's worker seed is drawn from it, not from torch's global
    # stream, so a check between epochs does not change the random numbers the training draws next.
    dl = DataLoader(ds, batch_size=p["batch_size"] * 2, num_workers=p["num_workers"],
                    generator=torch.Generator().manual_seed(0))
    df["score"] = predict(model, dl, amp, 1)        # the sigmoid of the score: the same order
    def rho(d: pd.DataFrame) -> float:
        return float(d["score"].rank().corr(d[TARGET].rank()))
    out = {"spearman": rho(df)}
    out.update({f"spearman_fold{k}": rho(g) for k, g in df.groupby("fold")})
    out["spearman_within_page"] = float(np.nanmean([rho(g) for _, g in df.groupby("page_id") if len(g) > 2]))
    return out, df[["image_id", TARGET, "fold", "page_id", "score"]]


def main() -> None:
    ap = argparse.ArgumentParser(description="Rank pretraining on unlabelled photographs")
    ap.add_argument("--config", default="configs/pretrain_rank_768.yaml")
    ap.add_argument("--out", default="models/pretrain_rank_768")
    ap.add_argument("--epochs", type=int, default=None, help="overrides pretrain.epochs (a short test)")
    ap.add_argument("--limit", type=int, default=None, help="only this many photographs (a short test)")
    ap.add_argument("--check-every", type=int, default=None,
                    help="overrides pretrain.check_every: the readability check every this many epochs (0: only at the end)")
    a = ap.parse_args()

    cfg = load_config(a.config)
    p = cfg["pretrain"]
    epochs = a.epochs or p["epochs"]
    check_every = p.get("check_every", 0) if a.check_every is None else a.check_every
    name = f"{cfg['model'].get('name', 'smallcnn')}_{size_tag(cfg['data']['image_size'])}_rank"
    tracking.start({**cfg, "out": a.out}, name, group=Path(a.out).name, job_type="pretrain")
    seed_everything(cfg["seed"])

    # Every photograph of the listed splits, labels never read: training and test photographs alike.
    paths = []
    for split in p.get("splits", ["train", "test"]):
        ids = (train_table(cfg) if split == "train" else test_table(cfg))["image_id"]
        paths += [cache_path(cfg, split, i) for i in ids]
    missing = [q for q in paths if not q.exists()]
    if missing:
        raise SystemExit(f"{len(missing)} photographs are not resized yet (e.g. {missing[0]}); run python -m src.prepare first")
    if a.limit:
        paths = [paths[i] for i in np.linspace(0, len(paths) - 1, a.limit).astype(int)]
    ds = RankPairs(paths, cfg["data"]["image_size"], p.get("kinds", KINDS), p.get("min_gap", 0.15),
                   p.get("p_original", 0.3), p.get("max_shift", 16), p.get("aug"))
    g = torch.Generator().manual_seed(cfg["seed"])
    dl = DataLoader(ds, batch_size=p["batch_size"], shuffle=True, drop_last=True, num_workers=p["num_workers"],
                    pin_memory=True, generator=g, worker_init_fn=worker_init, persistent_workers=p["num_workers"] > 0)
    print(f"{name}: {len(ds)} photographs, {len(dl)} steps of {p['batch_size']} pairs per epoch, {epochs} epochs")

    dev = device()
    model = build_model(cfg, prior=0.5).to(dev)       # ImageNet weights; the head's output starts at 0
    groups = param_groups(model, p["weight_decay"], p["lr"], 1.0, True)
    opt = torch.optim.AdamW(groups, lr=p["lr"])
    total = epochs * len(dl)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: lr_at(s, total, p["warmup"]))
    amp = p.get("amp", True)

    # `check_every` (plan E1): the readability check during the pretraining too, so the log has a
    # curve of how the score learned without labels comes to order the photographs as the labels
    # do. Epoch 0 is the ImageNet network with its fresh head (a random direction in its
    # features), the point the curve starts from. The labels are read for the check only.
    def check_row(epoch: int) -> dict:
        start = time.time()
        check, _ = readability_check(model, cfg, p, amp, a.limit)
        print(f"  check after epoch {epoch}: Spearman {check['spearman']:.3f}, within a page "
              f"{check['spearman_within_page']:.3f} ({round(time.time() - start)} s)", flush=True)
        return {"spearman": check["spearman"], "spearman_within_page": check["spearman_within_page"]}

    log = []
    if check_every:
        row = {"epoch": 0, **check_row(0)}
        log.append(row)
        tracking.log(row)
    for epoch in range(1, epochs + 1):
        model.train()
        start, losses, right, by_kind = time.time(), [], [], {k: [] for k in KINDS}
        for x, kind in dl:
            x = x.to(dev, non_blocking=True)
            n, _, c, h, w = x.shape
            opt.zero_grad(set_to_none=True)
            with autocast(dev, amp):
                scores = model(x.view(n * 2, c, h, w)).view(n, 2)   # each copy on its own, not as a bag
            loss, ok = rank_loss(scores)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            losses.append(float(loss))
            right.append(ok.cpu())
            for k, o in zip(kind.tolist(), ok.cpu().tolist(), strict=True):
                by_kind[KINDS[k]].append(o)
        acc = float(torch.cat(right).mean())
        row = {"epoch": epoch, "rank_loss": float(np.mean(losses)), "pairs_right": acc,
               **{f"right_{k}": float(np.mean(v)) for k, v in by_kind.items() if v},
               "seconds": round(time.time() - start)}
        if check_every and (epoch % check_every == 0 or epoch == epochs):
            row.update(check_row(epoch))
        log.append(row)
        tracking.log({**row, "lr": sched.get_last_lr()[0]})
        print("  " + "  ".join(f"{k} {v:.4f}" if isinstance(v, float) else f"{k} {v}" for k, v in row.items()), flush=True)

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    torch.save({"config": cfg, "state_dict": model.state_dict(), "kind": "rank_pretrain", "epochs": epochs},
               out / f"{name}.pt")
    pd.DataFrame(log).to_csv(out / f"{name}_log.csv", index=False)

    # The go / no-go: does the learned score order the training photographs as their labels do?
    check, scores = readability_check(model, cfg, p, amp, a.limit)
    scores.to_csv(out / f"{name}_train_scores.csv", index=False)
    print(f"readability check (Spearman of the score against the label, original training photographs): "
          f"all {check['spearman']:.3f}, within a page {check['spearman_within_page']:.3f}, folds "
          + " / ".join(f"{v:.3f}" for k, v in check.items() if k.startswith("spearman_fold")))
    tracking.finish(check)
    print(f"-> {out / (name + '.pt')}")


if __name__ == "__main__":
    main()
