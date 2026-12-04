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


def fit(path: Path, size) -> np.ndarray:
    """The photograph as grey uint8, turned if needed and resized to be as large as fits the canvas.

    `size` is the config's image_size: one number for a square, [height, width]
    for a rectangle. On a portrait rectangle such as [1024, 768] a landscape
    photograph is first turned a quarter turn clockwise (and a portrait one on
    a landscape rectangle), so that the page fills the canvas instead of a
    strip of it: the landscape photographs are portrait pages held sideways.
    On a square nothing is turned.

    Area averaging when shrinking, so that fine blur survives the resize as
    well as it can; that blur is what the label is mostly about. Grey, as in
    labs 3 and 4: the cache keeps the colour for whoever needs it.
    """
    im = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    H, W = canvas(size)
    h, w = im.shape
    if (H > W and w > h) or (W > H and h > w):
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


def letterbox(path: Path, size) -> np.ndarray:
    """The photograph as grey uint8 (height, width), as large as fits, centred on mid-grey."""
    return place(fit(path, size), size)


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


class Photos(Dataset):
    """Photographs from the resize cache, letterboxed, as float tensors (1, height, width) in [0, 1].

    `size` is the config's image_size: one number (a square) or [height, width].

    With `augment`, each photograph is mirrored left-right with probability
    1/2 and shifted by up to `max_shift` px (lab 4's "safe" augmentation).
    Blur is what the label measures, so it is never changed. With `aug` (the
    config's `train.aug`) the photograph is first changed gently in scale,
    gamma, contrast and light, as `jitter` describes; without it, nothing else
    happens and the same random numbers are drawn as before.
    """

    def __init__(self, paths, targets=None, size=768, augment: bool = False,
                 max_shift: int = 16, aug: dict | None = None):
        self.paths = list(paths)
        self.targets = None if targets is None else np.asarray(targets, np.float32)
        self.size, self.augment, self.max_shift = canvas(size), augment, max_shift
        self.aug = aug if augment else None

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, i: int):
        if self.aug:
            x = place(jitter(fit(self.paths[i], self.size), self.aug), self.size)
        else:
            x = letterbox(self.paths[i], self.size)
        if self.augment:
            if np.random.rand() < 0.5:
                x = x[:, ::-1]
            s = self.max_shift
            if s:
                pad = np.pad(x, s, constant_values=GREY)
                dy, dx = np.random.randint(0, 2 * s + 1, size=2)
                x = pad[dy:dy + self.size[0], dx:dx + self.size[1]]
        x = torch.from_numpy(np.ascontiguousarray(x)[None]).float().div_(255)
        y = torch.tensor(self.targets[i]) if self.targets is not None else torch.tensor(float("nan"))
        return x, y


def worker_init(worker_id: int) -> None:
    # each DataLoader worker gets its own numpy stream, derived from torch's seed
    np.random.seed(torch.initial_seed() % 2**32)
