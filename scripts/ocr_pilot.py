#!/usr/bin/env python3
"""Plan N4's pilot: can Tesseract reproduce the labels' character error rate on training photographs?

    apt-get install -y tesseract-ocr tesseract-ocr-hun && pip install pytesseract rapidfuzz
    python scripts/ocr_pilot.py --pages 20 --out models/ocr_pilot

Training data only; nothing here runs at prediction time, and no test
photograph is read. The question it answers: if degraded copies of training
photographs were made (synthetic data, which the course allows), could they be
given real labels by OCR? Only if an engine's error tracks the labels' `cer`.

For each sampled page, the reference text is Tesseract's reading of the
page's best photograph (label at least --min-best, 0.98 by default: almost
error-free). Every other eval_ok photograph of the page is read too, and its
character error against that reference (Levenshtein distance / reference
length, whitespace collapsed) is compared with its label's `cer`: Pearson and
Spearman, overall, within page and by family. N4 makes sense only with
r >= 0.9; an earlier pilot with another engine reached 0.55.

Writes ocr_pilot.csv (one row per photograph) and prints the table.
"""
from __future__ import annotations

import argparse
import os
import re
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

LANGS = {"en": "eng", "hu": "hun"}


def read(job: tuple[str, str, str]) -> tuple[str, str]:
    import pytesseract
    from PIL import Image
    image_id, path, lang = job
    text = pytesseract.image_to_string(Image.open(path), lang=lang, config=f"--psm {PSM}")
    return image_id, re.sub(r"\s+", " ", text).strip()


def cer(hyp: str, ref: str) -> float:
    from rapidfuzz.distance import Levenshtein
    return Levenshtein.distance(hyp, ref) / max(1, len(ref))


def main() -> int:
    global PSM
    ap = argparse.ArgumentParser(description="Tesseract against the labels' cer (plan N4's pilot)")
    ap.add_argument("--raw", default="data/raw")
    ap.add_argument("--pages", type=int, default=20, help="pages sampled, spread over the families")
    ap.add_argument("--min-best", type=float, default=0.98, help="the reference photograph's label at least this")
    ap.add_argument("--psm", type=int, default=3, help="Tesseract's page segmentation mode")
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 2)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="models/ocr_pilot")
    a = ap.parse_args()
    PSM = a.psm

    df = pd.read_csv(Path(a.raw) / "train.csv")
    df = df[df["eval_ok"] == 1]
    best = df.loc[df.groupby("page_id")["usability"].idxmax()]
    best = best[best["usability"] >= a.min_best]
    rng = np.random.default_rng(a.seed)
    fams = sorted(best["family"].unique())
    per = int(np.ceil(a.pages / len(fams)))
    pages = []
    for f in fams:
        ids = best.loc[best["family"] == f, "page_id"].to_numpy()
        pages += list(rng.permutation(ids)[:per])
    pages = pages[:a.pages]
    sub = df[df["page_id"].isin(pages)].copy()
    ref_ids = set(best.loc[best["page_id"].isin(pages), "image_id"])
    print(f"{len(pages)} pages ({', '.join(fams)}), {len(sub)} photographs, {a.workers} workers, psm {a.psm}", flush=True)

    jobs = [(r.image_id, str(Path(a.raw) / "train" / f"{r.image_id}.jpg"), LANGS.get(r.lang, "eng+hun"))
            for r in sub.itertuples()]
    texts = {}
    with ProcessPoolExecutor(a.workers, initializer=_init, initargs=(a.psm,)) as ex:
        for i, (image_id, text) in enumerate(ex.map(read, jobs, chunksize=4), 1):
            texts[image_id] = text
            if i % 50 == 0 or i == len(jobs):
                print(f"  read {i}/{len(jobs)}", flush=True)

    ref_text = {r.page_id: texts[r.image_id] for r in best[best["page_id"].isin(pages)].itertuples()}
    sub["ref_chars"] = sub["page_id"].map(lambda p: len(ref_text[p]))
    sub["ocr_cer"] = [cer(texts[r.image_id], ref_text[r.page_id]) for r in sub.itertuples()]
    sub["is_ref"] = sub["image_id"].isin(ref_ids)
    d = sub[~sub["is_ref"]]

    def stats(g: pd.DataFrame) -> dict:
        x, y = g["ocr_cer"].clip(upper=1), g["cer"].clip(upper=1)
        return {"n": len(g), "pearson": x.corr(y), "spearman": x.rank().corr(y.rank()),
                "label_cer_mean": y.mean(), "ocr_cer_mean": x.mean()}

    rows = {"all": stats(d)}
    rows.update({f"family {f}": stats(g) for f, g in d.groupby("family")})
    within = [g["ocr_cer"].corr(g["cer"]) for _, g in d.groupby("page_id") if len(g) > 2 and g["cer"].std() > 0]
    tab = pd.DataFrame(rows).T
    print("\nTesseract's error against the best photograph's reading, compared with the label's cer "
          "(both clipped at 1):")
    print(tab.to_string(float_format="{:.3f}".format))
    print(f"\nwithin a page (mean Pearson over {len(within)} pages): {np.nanmean(within):.3f}")
    print(f"reference texts: median {int(np.median(list(map(len, ref_text.values()))))} characters, "
          f"shortest {min(map(len, ref_text.values()))}")
    verdict = tab.loc["all", "pearson"]
    print(f"\nverdict: r = {verdict:.3f} -> " + ("relabelling is worth it (>= 0.9)" if verdict >= 0.9 else
          "too far from the labels for relabelling (< 0.9)"))

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    sub.drop(columns=[c for c in sub.columns if c not in
                      ["image_id", "page_id", "family", "lang", "size_pt", "usability", "cer", "ocr_cer",
                       "ref_chars", "is_ref"]]).to_csv(out / "ocr_pilot.csv", index=False)
    print(f"-> {out / 'ocr_pilot.csv'}")
    return 0


PSM = 3


def _init(psm: int) -> None:
    global PSM
    PSM = psm


if __name__ == "__main__":
    sys.exit(main())
