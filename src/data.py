"""The data: the tables, the folds, the resized copies, and the photographs as the network sees them.

Anything that touches pixels lives here and nowhere else. If training and
prediction prepared an image in two slightly different ways, the difference
would not show in the validation score and would show on the leaderboard.
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset

TARGET = "usability"
GREY = 128


# ------------------------------------------------------------------ tables

def train_table(cfg: dict) -> pd.DataFrame:
    return pd.read_csv(Path(cfg["data"]["raw"]) / "train.csv")


def test_table(cfg: dict) -> pd.DataFrame:
    return pd.read_csv(Path(cfg["data"]["raw"]) / "sample_submission.csv")[["image_id"]]


def assign_folds(df: pd.DataFrame, column: str, n_folds: int) -> np.ndarray:
    """A fold number per row; every unit of `column` lands whole in one fold.

    Units are dealt largest first to the fold with the fewest photographs so
    far, which keeps the folds close in size. Deterministic: the same table
    gives the same folds on every machine.
    """
    sizes = df[column].value_counts().sort_index()
    order = sorted(sizes.index, key=lambda u: (-sizes[u], u))
    load, fold_of = [0] * n_folds, {}
    for u in order:
        k = int(np.argmin(load))
        fold_of[u] = k
        load[k] += sizes[u]
    return df[column].map(fold_of).to_numpy()


def page_subset(df: pd.DataFrame, fraction: float, seed: int) -> pd.DataFrame:
    """The rows of a `fraction` of the pages in `df`, every photograph of a chosen page kept.

    The config's `data.train_fraction` (src/train.py), for the label-efficiency
    runs of plan E1: fewer labelled pages, not fewer photographs of each page,
    since the pages are what is scarce. Drawn within each `family`, at least
    one page per family, so that a small fraction still has every kind of page.
    The draw depends only on the pages and `seed`, not on the config's network,
    so two configs with the same seed and fraction train on the same pages; and
    each family's pages are shuffled once and the first ones kept, so a smaller
    fraction's pages are always among a larger one's (25 % inside 50 %).
    """
    if not 0 < fraction <= 1:
        raise ValueError(f"train_fraction must be in (0, 1], got {fraction}")
    if fraction == 1:
        return df
    rng = np.random.default_rng(seed)
    pages = df[["page_id", "family"]].drop_duplicates().sort_values(["family", "page_id"])
    keep = []
    for _, g in pages.groupby("family", sort=True):
        n = max(1, round(fraction * len(g)))
        keep += rng.permutation(g["page_id"].to_numpy())[:n].tolist()
    return df[df["page_id"].isin(keep)]


# ------------------------------------------------------------------ images

def cache_path(cfg: dict, split: str, image_id: str) -> Path:
    return Path(cfg["data"]["work"]) / f"{split}_{cfg['data']['cache_size']}" / f"{image_id}.jpg"


def resize_photo(src: Path, dst: Path, size: int) -> None:
    """Long side to `size` px, aspect kept. Used for training and test photographs alike."""
    im = Image.open(src)
    im.draft("RGB", (size, size))          # decode the JPEG at 1/2 or 1/4 scale when that is enough
    im = im.convert("RGB")
    im.thumbnail((size, size), Image.LANCZOS)
    dst.parent.mkdir(parents=True, exist_ok=True)
    im.save(dst, quality=95)


def canvas(size) -> tuple[int, int]:
    """The config's image_size as (height, width): one number is a square, [height, width] a rectangle."""
    if isinstance(size, (list, tuple)):
        h, w = size
        return int(h), int(w)
    return int(size), int(size)


def size_tag(size) -> str:
    """image_size as it appears in run and file names: 768 for a square, 1024x768 for [1024, 768]."""
    h, w = canvas(size)
    return str(h) if h == w else f"{h}x{w}"


def fit(path: Path, size, upright: bool = False) -> np.ndarray:
    """The photograph as grey uint8, turned if needed and resized to be as large as fits the canvas.

    `size` is the config's image_size: one number for a square, [height, width]
    for a rectangle. On a portrait rectangle such as [1024, 768] a landscape
    photograph is first turned a quarter turn clockwise (and a portrait one on
    a landscape rectangle), so that the page fills the canvas instead of a
    strip of it: the landscape photographs are portrait pages held sideways.
    On a square nothing is turned, unless `upright` (the config's
    `data.upright`): then a landscape photograph is turned a quarter turn
    clockwise there too, so that every page stands upright or upside down,
    never sideways.

    Area averaging when shrinking, so that fine blur survives the resize as
    well as it can; that blur is what the label is mostly about. Grey, as in
    labs 3 and 4: the cache keeps the colour for whoever needs it.
    """
    im = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    H, W = canvas(size)
    h, w = im.shape
    if (H > W and w > h) or (W > H and h > w) or (upright and H == W and w > h):
        im = cv2.rotate(im, cv2.ROTATE_90_CLOCKWISE)
        h, w = im.shape
    s = min(H / h, W / w)
    if s != 1.0:
        im = cv2.resize(im, (round(w * s), round(h * s)),
                        interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC)
    return im


def place(im: np.ndarray, size) -> np.ndarray:
    """`im` centred on a mid-grey canvas of the config's image_size."""
    H, W = canvas(size)
    h, w = im.shape
    out = np.full((H, W), GREY, np.uint8)
    top, left = (H - h) // 2, (W - w) // 2
    out[top:top + h, left:left + w] = im
    return out


def letterbox(path: Path, size, upright: bool = False) -> np.ndarray:
    """The photograph as grey uint8 (height, width), as large as fits, centred on mid-grey."""
    return place(fit(path, size, upright), size)


def jitter(im: np.ndarray, aug: dict) -> np.ndarray:
    """The extra training augmentation of `train.aug`, on the photograph before it is placed on the canvas.

    Aimed at what differs on the test set: its photographs come from other
    phones in other rooms, and are darker, with more contrast and more uneven
    light than the training ones. Each change is global and gentle, so that it
    imitates another room or another phone without changing how well the page
    can be read; nothing blurs, sharpens or adds noise, since that is what the
    label measures. The letterbox border stays mid-grey, as at prediction.

      scale:    [lo, hi]  the page shrunk by a factor drawn from this range (more grey around it)
      gamma:    [lo, hi]  pixel values raised to a power drawn log-uniformly from this range
      contrast: [lo, hi]  the spread around the page's mean multiplied by a factor from this range
      light:    a         a linear brightness ramp across the page in a random direction, the brightness
                          multiplied by 1 +- up to a at the edges (up to 1.4 a in the corners)
      p:        each of gamma, contrast and light is applied with this probability (default 0.8)
    """
    p = aug.get("p", 0.8)
    if aug.get("scale"):
        s = np.random.uniform(*aug["scale"])
        h, w = im.shape
        if s < 1.0:
            im = cv2.resize(im, (max(1, round(w * s)), max(1, round(h * s))), interpolation=cv2.INTER_AREA)
    x = im.astype(np.float32) / 255
    if aug.get("gamma") and np.random.rand() < p:
        lo, hi = aug["gamma"]
        x = x ** float(np.exp(np.random.uniform(np.log(lo), np.log(hi))))
    if aug.get("contrast") and np.random.rand() < p:
        m = float(x.mean())
        x = m + (x - m) * np.random.uniform(*aug["contrast"])
    if aug.get("light") and np.random.rand() < p:
        h, w = x.shape
        a, t = np.random.uniform(0, aug["light"]), np.random.uniform(0, 2 * np.pi)
        v = np.linspace(-1, 1, h, dtype=np.float32)[:, None]
        u = np.linspace(-1, 1, w, dtype=np.float32)[None, :]
        x = x * (1 + a * (np.cos(t) * u + np.sin(t) * v))
    return (np.clip(x, 0, 1) * 255 + 0.5).astype(np.uint8)


def jitter_crops(im: np.ndarray, boxes, crop: int, aug: dict) -> list[np.ndarray]:
    """`jitter` without `scale` on the whole photograph `im`, but computed only for the crops at `boxes`.

    The same changes as cropping `jitter(im, aug)`, at a fraction of the cost
    on a 2048 px photograph: gamma and contrast depend only on a pixel's value,
    so they become one 256-entry table, with the contrast's mean taken over the
    whole photograph from its histogram; the light ramp is evaluated in the
    whole photograph's coordinates, so it still runs across the page.
    """
    p = aug.get("p", 0.8)
    h, w = im.shape
    lut = np.arange(256, dtype=np.float32) / 255
    if aug.get("gamma") and np.random.rand() < p:
        lo, hi = aug["gamma"]
        lut = lut ** float(np.exp(np.random.uniform(np.log(lo), np.log(hi))))
    if aug.get("contrast") and np.random.rand() < p:
        hist = np.bincount(im.ravel(), minlength=256)
        m = float((hist * lut).sum() / hist.sum())
        lut = m + (lut - m) * np.random.uniform(*aug["contrast"])
    out = [lut[im[t:t + crop, l:l + crop]] for t, l in boxes]
    if aug.get("light") and np.random.rand() < p:
        a, th = np.random.uniform(0, aug["light"]), np.random.uniform(0, 2 * np.pi)
        v = np.linspace(-1, 1, h, dtype=np.float32)[:, None]
        u = np.linspace(-1, 1, w, dtype=np.float32)[None, :]
        out = [x * (1 + a * (np.cos(th) * u[:, l:l + crop] + np.sin(th) * v[t:t + crop]))
               for x, (t, l) in zip(out, boxes, strict=True)]
    return [(np.clip(x, 0, 1) * 255 + 0.5).astype(np.uint8) for x in out]


class Photos(Dataset):
    """Photographs from the resize cache, letterboxed, as float tensors (1, height, width) in [0, 1].

    `size` is the config's image_size: one number (a square) or [height, width].

    With `augment`, each photograph is mirrored left-right with probability
    1/2 and shifted by up to `max_shift` px (lab 4's "safe" augmentation).
    Blur is what the label measures, so it is never changed. With `aug` (the
    config's `train.aug`) the photograph is first changed gently in scale,
    gamma, contrast and light, as `jitter` describes; without it, nothing else
    happens and the same random numbers are drawn as before.

    `upright` (the config's `data.upright`) turns landscape photographs upright
    on a square canvas too (`fit`), in training and prediction alike. With
    `rot180` (the config's `train.rot180`) a training photograph is also
    turned a half turn with probability 1/2, so that the network does not
    learn which way up a page stands: the quarter turn cannot know which way a
    page was lying. Without it, no extra random number is drawn.

    With `rot90` (the config's `train.rot90`, a square canvas only) a training
    photograph is turned by 0, 90, 180 or 270 degrees at random, after it is
    placed on the canvas: with the mirror, every turn of the square. The label
    stays, as the labelling straightened every page by its markers. The test
    has twice the training set's landscape photographs and 144 portrait pages
    lying sideways in a 1:2 frame (training: one). `predict.tta: 8` predicts
    all eight views. Without it, no extra random number is drawn.
    """

    def __init__(self, paths, targets=None, size=768, augment: bool = False,
                 max_shift: int = 16, aug: dict | None = None,
                 upright: bool = False, rot180: bool = False, rot90: bool = False):
        self.paths = list(paths)
        self.targets = None if targets is None else np.asarray(targets, np.float32)
        self.size, self.augment, self.max_shift = canvas(size), augment, max_shift
        self.aug = aug if augment else None
        self.upright, self.rot180 = bool(upright), bool(rot180) and augment
        self.rot90 = bool(rot90) and augment
        if self.rot90 and self.size[0] != self.size[1]:
            raise ValueError(f"train.rot90 needs a square canvas, not {self.size}")

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, i: int):
        if self.aug:
            x = place(jitter(fit(self.paths[i], self.size, self.upright), self.aug), self.size)
        else:
            x = letterbox(self.paths[i], self.size, self.upright)
        if self.augment:
            if np.random.rand() < 0.5:
                x = x[:, ::-1]
            if self.rot180 and np.random.rand() < 0.5:
                x = x[::-1, ::-1]
            if self.rot90:
                x = np.rot90(x, np.random.randint(4))
            s = self.max_shift
            if s:
                pad = np.pad(x, s, constant_values=GREY)
                dy, dx = np.random.randint(0, 2 * s + 1, size=2)
                x = pad[dy:dy + self.size[0], dx:dx + self.size[1]]
        x = torch.from_numpy(np.ascontiguousarray(x)[None]).float().div_(255)
        y = torch.tensor(self.targets[i]) if self.targets is not None else torch.tensor(float("nan"))
        return x, y


def text_windows(im: np.ndarray, crop: int) -> np.ndarray:
    """(top, left) of the crop windows that lie on the page's text, in reading order.

    Candidate windows of crop x crop px sit on a half-overlapping grid. Text
    is small dark marks on bright paper: a morphological black-hat (closing
    minus the image, with a kernel a little wider than a letter's stroke)
    responds to exactly that, and hardly to the edge of a desk, a shadow or a
    blank sheet. A window is kept if its mean brightness is in the brighter
    half of all windows and its mean black-hat in the upper half of those.
    Measured on a 1/4 copy, so it costs little next to decoding the photograph.
    """
    h, w = im.shape
    step, f = crop // 2, 4
    small = cv2.resize(im, (max(1, w // f), max(1, h // f)), interpolation=cv2.INTER_AREA)
    ink = cv2.morphologyEx(small, cv2.MORPH_BLACKHAT, np.ones((5, 5), np.uint8)).astype(np.float32)
    small = small.astype(np.float32)
    def starts(n: int) -> list[int]:
        s = list(range(0, n - crop + 1, step))
        return s if s[-1] == n - crop else s + [n - crop]
    boxes = np.array([(t, l) for t in starts(h) for l in starts(w)])
    def window(a: np.ndarray, t: int, l: int) -> np.ndarray:
        return a[t // f:max(t // f + 1, (t + crop) // f), l // f:max(l // f + 1, (l + crop) // f)]
    stats = np.array([(window(small, t, l).mean(), window(ink, t, l).mean()) for t, l in boxes])
    bright = stats[:, 0] >= np.median(stats[:, 0])
    text = bright & (stats[:, 1] >= np.median(stats[bright, 1]))
    return boxes[text] if text.any() else boxes


class Crops(Dataset):
    """Photographs as bags of crops at full resolution: (K, 1, crop, crop) float tensors in [0, 1].

    The config's `data.crops` switches this on (`make_dataset`); `image_size`
    is then the side of each square crop. Every photograph is read from the
    original JPEG in data/raw and scaled so that its long side is
    `long_side` px (2048, the size of the test photographs; a few training
    photographs are smaller), so that letters have the same size in every
    photograph. Crops are taken only where `text_windows` finds text.

    Training (`augment`): `train` random text windows, each moved by up to a
    quarter of a crop, mirrored with probability 1/2 and, with `rot90`, turned
    by a random number of quarter turns (pages lie sideways in a sixth of the
    test photographs); the config's `train.aug` changes the whole photograph
    before cropping, so its light ramp runs across the page as before.
    Prediction: `eval` windows spread evenly over the text windows in reading
    order, the same every time. Nothing is blurred or sharpened: crops are cut
    from the full-resolution pixels, which is the point.
    """

    def __init__(self, paths, targets=None, crop: int = 256, crops: dict | None = None,
                 augment: bool = False, aug: dict | None = None):
        c = crops or {}
        self.paths = list(paths)
        self.targets = None if targets is None else np.asarray(targets, np.float32)
        self.crop, self.long_side = int(crop), int(c.get("long_side", 2048))
        self.k = int(c.get("train", 8)) if augment else int(c.get("eval", 16))
        self.rot90, self.augment = bool(c.get("rot90", False)), augment
        self.aug = aug if augment else None

    def __len__(self) -> int:
        return len(self.paths)

    def photo(self, i: int) -> np.ndarray:
        """The photograph in grey, long side `long_side`, padded with mid-grey up to at least one crop."""
        im = cv2.imread(str(self.paths[i]), cv2.IMREAD_GRAYSCALE)
        if im is None:
            raise FileNotFoundError(self.paths[i])
        h, w = im.shape
        s = self.long_side / max(h, w)
        if s != 1.0:
            im = cv2.resize(im, (round(w * s), round(h * s)),
                            interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC)
        h, w = im.shape
        if h < self.crop or w < self.crop:
            im = np.pad(im, ((0, max(0, self.crop - h)), (0, max(0, self.crop - w))), constant_values=GREY)
        return im

    def __getitem__(self, i: int):
        im = self.photo(i)
        boxes = text_windows(im, self.crop)            # on the photograph as it is, before any augmentation
        h, w, c = *im.shape, self.crop
        if self.augment:
            pick = boxes[np.random.choice(len(boxes), self.k, replace=len(boxes) < self.k)]
            d = c // 4
            pick = pick + np.random.randint(-d, d + 1, size=pick.shape)
            pick = np.clip(pick, 0, [h - c, w - c])
        else:
            pick = boxes[np.linspace(0, len(boxes) - 1, self.k).round().astype(int)]
        if self.aug:                                   # train.aug on the whole photograph, computed for the crops only
            crops = jitter_crops(im, pick, c, self.aug)
        else:
            crops = [im[t:t + c, l:l + c] for t, l in pick]
        out = []
        for x in crops:
            if self.augment:
                if np.random.rand() < 0.5:
                    x = x[:, ::-1]
                if self.rot90:
                    x = np.rot90(x, np.random.randint(4))
            out.append(np.ascontiguousarray(x))
        x = torch.from_numpy(np.stack(out)[:, None]).float().div_(255)
        y = torch.tensor(self.targets[i]) if self.targets is not None else torch.tensor(float("nan"))
        return x, y


# ------------------------------------------------------------------ the dataset a config asks for

def crops_of(cfg: dict) -> dict | None:
    """The config's `data.crops` settings, or None for whole letterboxed photographs."""
    return cfg["data"].get("crops") or None


def photo_path(cfg: dict, split: str, image_id: str) -> Path:
    """Where the dataset reads a photograph: the original in data/raw for crops, else the resized copy."""
    if crops_of(cfg):
        return Path(cfg["data"]["raw"]) / split / f"{image_id}.jpg"
    return cache_path(cfg, split, image_id)


def run_tag(cfg: dict) -> str:
    """The input part of run names: 768 or 1024x768 for whole photographs, crops256 for bags of crops."""
    size = cfg["data"]["image_size"]
    return f"crops{canvas(size)[0]}" if crops_of(cfg) else size_tag(size)


def make_dataset(cfg: dict, split, ids, targets=None, augment: bool = False) -> Dataset:
    """The photographs `ids` of `split` as the config's network sees them: letterboxed, or as bags of crops.

    `augment` only for the training loader. Every script builds its data here,
    so training, validation, rescoring and prediction cannot prepare an image
    in two different ways. `split` is "train" or "test", or one of them per
    photograph (training with pseudo-labelled test photographs, plan P5-1).
    """
    d, t = cfg["data"], cfg["train"]
    ids = list(ids)
    splits = [split] * len(ids) if isinstance(split, str) else list(split)
    paths = [photo_path(cfg, s, i) for s, i in zip(splits, ids, strict=True)]
    if crops_of(cfg):
        return Crops(paths, targets, crop=canvas(d["image_size"])[0], crops=crops_of(cfg),
                     augment=augment, aug=t.get("aug"))
    upright = bool(d.get("upright", False))
    if augment:
        return Photos(paths, targets, size=d["image_size"], augment=True, max_shift=t["max_shift"], aug=t.get("aug"),
                      upright=upright, rot180=t.get("rot180", False), rot90=t.get("rot90", False))
    return Photos(paths, targets, size=d["image_size"], upright=upright)


class Weighted(Dataset):
    """A dataset's (x, y) with a weight per item appended: (x, y, w). The loss weights of src/train.py."""

    def __init__(self, ds: Dataset, weights):
        self.ds, self.w = ds, torch.as_tensor(np.asarray(weights, dtype=np.float32))
        if len(self.w) != len(ds):
            raise ValueError(f"{len(self.w)} weights for {len(ds)} items")

    def __len__(self) -> int:
        return len(self.ds)

    def __getitem__(self, i: int):
        x, y = self.ds[i]
        return x, y, self.w[i]


def pseudo_table(cfg: dict, fold) -> pd.DataFrame:
    """The pseudo-labelled test photographs for a run (plan P5-1): image_id, the target, the weight.

    The config's `data.pseudo`:
      dir         the folder scripts/pseudo_labels.py wrote: pseudo_fold<k>.csv per fold, pseudo_foldall.csv
      weight      the loss weight of a test photograph, relative to a training photograph (0.5)
      confidence  true: also times min(1, median sd / sd), sd the spread of the teacher's members on
                  that photograph, so that photographs the members disagree on count less
      map         optional: label_shift.json of scripts/label_shift.py; its linear map for this fold
                  (fitted without the fold) is applied to the targets first, clipped to [0, 1]
    The fold k run reads pseudo_fold<k>.csv, made by models that never saw fold k: no validation
    label reaches the run through its teacher. The `all` run reads pseudo_foldall.csv.
    """
    p = cfg["data"]["pseudo"]
    df = pd.read_csv(Path(p["dir"]) / f"pseudo_fold{fold}.csv")
    y = df["usability"].to_numpy(dtype=np.float64)
    if p.get("map"):
        import json
        maps = json.loads(Path(p["map"]).read_text(encoding="utf-8"))["maps"]
        a, b = maps[str(fold)]
        y = np.clip(a + b * y, 0, 1)
    w = np.full(len(df), float(p.get("weight", 0.5)))
    if p.get("confidence", True) and "sd" in df and np.median(df["sd"]) > 0:   # one teacher (sd 0): no factor
        sd = df["sd"].to_numpy(dtype=np.float64)
        w *= np.minimum(1.0, np.median(sd) / np.maximum(sd, 1e-6))
    return pd.DataFrame({"image_id": df["image_id"], TARGET: y, "weight": w})


def worker_init(worker_id: int) -> None:
    # each DataLoader worker gets its own numpy stream, derived from torch's seed
    np.random.seed(torch.initial_seed() % 2**32)
