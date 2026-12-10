#!/usr/bin/env python3
"""Plan E1: the self-supervised pretraining's results in one table and three figures.

    python scripts/e1_report.py --pretrain models/pretrain_rank_768 --root models \\
        --handmade models/e1_handmade --out models/e1_report

Reads what the E1 runs wrote, trains nothing:
  --pretrain  src/pretrain.py's folder: *_rank_log.csv (loss, pairs right per
              degradation, and with pretrain.check_every the readability
              check per epoch)
  --root      the model folders, by config name (a missing one is skipped):
                convnext_tiny_768_aug            fine-tuned from ImageNet, all pages (step 8)
                convnext_tiny_768_aug_rank       fine-tuned from the pretraining, all pages (N1)
                convnext_tiny_768_aug_probe      only the head trained, on ImageNet's features
                convnext_tiny_768_aug_rank_probe only the head trained, on the pretraining's features
                convnext_tiny_768_aug[_rank]_pages25 / _pages50   25 % / 50 % of the training pages
  --handmade  scripts/handmade_quality.py's folder (optional): the best hand-made
              measure as a reference line in the readability figure

Writes to --out:
  e1_table.csv / e1_table.md   RMSE per fold (eval_ok), the mean of folds 0-1, out of fold when all 4 exist
  e1_pretraining.png           rank loss, and pairs ordered right per degradation, by epoch
  e1_readability.png           Spearman of the label-free score with the label, by epoch
  e1_label_efficiency.png      RMSE against the share of training pages, ImageNet vs pretrained (folds 0-1)
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# The reference palette (light surface): categorical slots in fixed order, text and grid inks.
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"]
INK, INK2, GRID, AXIS, SURFACE = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#ffffff"
KINDS = ["blur", "motion", "resolution", "jpeg", "noise", "fade"]   # src/degrade.py, in its order

RUNS = [  # folder, start, share of pages, how it trains
    ("convnext_tiny_768_aug", "ImageNet", 100, "fine-tune"),
    ("convnext_tiny_768_aug_rank", "pretrained", 100, "fine-tune"),
    ("convnext_tiny_768_aug_pages50", "ImageNet", 50, "fine-tune"),
    ("convnext_tiny_768_aug_rank_pages50", "pretrained", 50, "fine-tune"),
    ("convnext_tiny_768_aug_pages25", "ImageNet", 25, "fine-tune"),
    ("convnext_tiny_768_aug_rank_pages25", "pretrained", 25, "fine-tune"),
    ("convnext_tiny_768_aug_probe", "ImageNet", 100, "linear probe"),
    ("convnext_tiny_768_aug_rank_probe", "pretrained", 100, "linear probe"),
]
COLOUR = {"ImageNet": SERIES[0], "pretrained": SERIES[1]}


def style(ax, title: str, xlabel: str, ylabel: str) -> None:
    ax.set_facecolor(SURFACE)
    ax.set_title(title, loc="left", color=INK, fontsize=11)
    ax.set_xlabel(xlabel, color=INK2, fontsize=9)
    ax.set_ylabel(ylabel, color=INK2, fontsize=9)
    ax.tick_params(colors=INK2, labelsize=8, length=0)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)


def line(ax, x, y, colour, label):
    ax.plot(x, y, color=colour, linewidth=2, marker="o", markersize=8,
            markeredgecolor=SURFACE, markeredgewidth=2, label=label, solid_capstyle="round")


def label_ends(ax, items, gap: float = 0.06) -> None:
    """Name each line at its right end, in the text ink; nudged apart so that no two overlap.

    `items` are (last x, last y, text); `gap` is the least distance between labels as a share of the y range.
    """
    lo, hi = ax.get_ylim()
    d = gap * (hi - lo)
    items = sorted(items, key=lambda t: t[1])
    ys = []
    for _, y, _ in items:                                 # upwards: each label at least d above the last
        ys.append(max(y, ys[-1] + d) if ys else y)
    for i in range(len(ys) - 1, -1, -1):                  # downwards: none above the axes, the gap kept
        ys[i] = min(ys[i], hi if i == len(ys) - 1 else ys[i + 1] - d)
    for (x, _, text), y in zip(items, ys, strict=True):
        ax.annotate(text, (x, y), xytext=(8, 0), textcoords="offset points",
                    va="center", fontsize=8, color=INK, annotation_clip=False)


def fold_scores(folder: Path) -> dict[int, float]:
    """RMSE on the eval_ok photographs of each fold's *_val.csv."""
    out = {}
    for f in sorted(folder.glob("*_val.csv")):
        m = re.search(r"_fold(\d+)_", f.name)
        if not m:
            continue
        d = pd.read_csv(f)
        d = d[d["eval_ok"] == 1]
        out[int(m.group(1))] = float(np.sqrt(np.mean((d["pred"] - d["usability"]) ** 2)))
    return out


def oof(folder: Path) -> float | None:
    files = sorted(folder.glob("*_val.csv"))
    if len(files) != 4:
        return None
    d = pd.concat([pd.read_csv(f) for f in files])
    d = d[d["eval_ok"] == 1]
    return float(np.sqrt(np.mean((d["pred"] - d["usability"]) ** 2)))


def table(root: Path) -> pd.DataFrame:
    rows = []
    for name, start, pages, how in RUNS:
        folder = root / name
        if not folder.is_dir():
            print(f"  (no {folder}; skipped)")
            continue
        s = fold_scores(folder)
        if not s:
            print(f"  (no *_val.csv in {folder}; skipped)")
            continue
        row = {"run": name, "start": start, "pages_pct": pages, "training": how}
        row.update({f"fold{k}": s.get(k) for k in range(4)})
        row["mean_fold01"] = float(np.mean([s[0], s[1]])) if 0 in s and 1 in s else None
        row["oof"] = oof(folder)
        rows.append(row)
    return pd.DataFrame(rows)


def fig_pretraining(log: pd.DataFrame, out: Path) -> None:
    log = log[log["epoch"] > 0]
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4), facecolor=SURFACE)
    line(a, log["epoch"], log["rank_loss"], SERIES[0], "rank loss")
    style(a, "Rank loss (no labels used)", "epoch", "logistic rank loss")
    a.set_xticks(log["epoch"])
    for k, c in zip(KINDS, SERIES, strict=True):          # six lines: named by the legend, not at their ends
        col = f"right_{k}"
        if col in log:
            line(b, log["epoch"], log[col], c, k)
    style(b, "Pairs ordered right, by degradation", "epoch", "share of pairs")
    b.set_xticks(log["epoch"])
    b.legend(frameon=False, fontsize=8, labelcolor=INK, loc="lower right", ncols=2)
    fig.tight_layout()
    fig.savefig(out, dpi=160, facecolor=SURFACE)
    plt.close(fig)


def fig_readability(log: pd.DataFrame, handmade: pd.DataFrame | None, out: Path) -> bool:
    if "spearman" not in log or log["spearman"].notna().sum() < 2:
        print("  the pretraining log has no per-epoch check (pretrain.check_every); no readability figure")
        return False
    d = log.dropna(subset=["spearman"])
    fig, ax = plt.subplots(figsize=(7, 4.2), facecolor=SURFACE)
    line(ax, d["epoch"], d["spearman"], SERIES[0], "all photographs")
    line(ax, d["epoch"], d["spearman_within_page"], SERIES[1], "within a page")
    style(ax, "The label-free score against the label (Spearman, training photographs)",
          "epoch of pretraining (0: ImageNet, untrained head)", "Spearman correlation")
    ax.set_xticks(d["epoch"])
    ax.axhline(0, color=AXIS, linewidth=1)
    if handmade is not None and len(handmade):
        h = handmade.dropna(subset=["spearman_within_page"])
        h = h[h["score"].isin(["laplacian_var", "tenengrad", "contrast", "brightness"])]
        if len(h):
            best = h.loc[h["spearman_within_page"].abs().idxmax()]
            v = abs(float(best["spearman_within_page"]))
            ax.axhline(v, color=INK2, linewidth=1.2, linestyle=(0, (4, 3)))
            ax.set_ylim(top=max(ax.get_ylim()[1], v + 0.12))     # room for its label under the title
            ax.annotate(f"best hand-made measure within a page ({best['score']}, |ρ| {v:.2f})", (d["epoch"].iloc[0], v),
                        xytext=(0, 5), textcoords="offset points", fontsize=8, color=INK2)
    ax.legend(frameon=False, fontsize=8, labelcolor=INK, loc="lower right")
    label_ends(ax, [(d["epoch"].iloc[-1], d["spearman"].iloc[-1], "all"),
                    (d["epoch"].iloc[-1], d["spearman_within_page"].iloc[-1], "within a page")])
    fig.tight_layout()
    fig.savefig(out, dpi=160, facecolor=SURFACE)
    plt.close(fig)
    return True


def fig_label_efficiency(tab: pd.DataFrame, out: Path) -> bool:
    ft = tab[(tab["training"] == "fine-tune") & tab["mean_fold01"].notna()]
    if len(ft) == 0 or ft.groupby("start")["pages_pct"].nunique().max() < 2:
        print("  fewer than two shares of pages with folds 0 and 1; no label-efficiency figure")
        return False
    fig, ax = plt.subplots(figsize=(7, 4.2), facecolor=SURFACE)
    ends = []
    for start in ["ImageNet", "pretrained"]:
        d = ft[ft["start"] == start].sort_values("pages_pct")
        if len(d):
            line(ax, d["pages_pct"], d["mean_fold01"], COLOUR[start], f"from {start}")
            ends.append((d["pages_pct"].iloc[-1], d["mean_fold01"].iloc[-1], f"from {start}"))
            first = d.iloc[0]                                # one value label per line, where the gap should be widest
            ax.annotate(f"{first['mean_fold01']:.4f}", (first["pages_pct"], first["mean_fold01"]),
                        xytext=(0, 9), textcoords="offset points", ha="center", fontsize=8, color=INK)
    style(ax, "Label efficiency: RMSE against the share of training pages (folds 0 and 1)",
          "training pages used (%)", "validation RMSE (eval_ok), lower is better")
    ax.set_xticks(sorted(ft["pages_pct"].unique()))
    ax.legend(frameon=False, fontsize=8, labelcolor=INK, loc="upper right")
    ax.set_xlim(right=ax.get_xlim()[1] + 12)
    label_ends(ax, ends)
    fig.tight_layout()
    fig.savefig(out, dpi=160, facecolor=SURFACE)
    plt.close(fig)
    return True


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--pretrain", default="models/pretrain_rank_768")
    ap.add_argument("--root", default="models")
    ap.add_argument("--handmade", default=None)
    ap.add_argument("--out", default="models/e1_report")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    logs = sorted(Path(a.pretrain).glob("*_rank_log.csv"))
    if logs:
        log = pd.read_csv(logs[0])
        print(f"pretraining log: {logs[0]}")
        fig_pretraining(log, out / "e1_pretraining.png")
        hm = Path(a.handmade) / "handmade_table.csv" if a.handmade else None
        fig_readability(log, pd.read_csv(hm) if hm and hm.exists() else None, out / "e1_readability.png")
    else:
        print(f"no *_rank_log.csv in {a.pretrain}; no pretraining figures")

    tab = table(Path(a.root))
    if len(tab):
        tab.to_csv(out / "e1_table.csv", index=False)
        (out / "e1_table.md").write_text(markdown(tab), encoding="utf-8")
        print("\n" + tab.to_string(index=False, float_format="{:.4f}".format, na_rep=""))
        fig_label_efficiency(tab, out / "e1_label_efficiency.png")
    print(f"\n-> {out}")
    return 0


def markdown(tab: pd.DataFrame) -> str:
    """The table as Markdown, numbers to 4 places, empty where a fold was not run (no tabulate needed)."""
    def cell(v) -> str:
        if v is None or (isinstance(v, float) and np.isnan(v)):
            return ""
        return f"{v:.4f}" if isinstance(v, float) else str(v)
    rows = ["| " + " | ".join(tab.columns) + " |", "|" + "---|" * len(tab.columns)]
    rows += ["| " + " | ".join(cell(v) for v in r) + " |" for r in tab.itertuples(index=False)]
    return "\n".join(rows) + "\n"


if __name__ == "__main__":
    sys.exit(main())
