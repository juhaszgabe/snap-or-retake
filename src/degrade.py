"""Degradations that make a page harder to read, each with a strength in [0, 1]: the pretext of src/pretrain.py.

Unlike the photometric augmentation (src/data.py, jitter), these change what
the label measures: a more blurred, coarser, noisier or more faded copy of a
photograph never reads better than the copy it was made from. Nothing here
is used to train on labels; the labels of degraded copies are unknown. They
only give pairs whose order is certain: the copy degraded less is the more
readable one.

Every function takes the page as grey uint8 at the size the network sees
(after `fit`, before the canvas), so a strength means the same amount of
damage at the network's input for every photograph, and returns the same shape.

  blur        Gaussian blur, sigma up to 3 px (out of focus)
  motion      a straight motion streak up to 13 px long, at a random angle (a shaking hand)
  resolution  shrunk to as little as a quarter and enlarged back (a distant or cheap camera)
  jpeg        JPEG quality from 95 down to 10 (blocking, ringing round the letters)
  noise       Gaussian noise up to 25 grey levels (a dark room, a small sensor)
  fade        contrast cut by up to 80 % and brightness by up to 50 % (a dim, washed-out page)
"""
from __future__ import annotations

import cv2
import numpy as np

KINDS = ("blur", "motion", "resolution", "jpeg", "noise", "fade")


def blur(im: np.ndarray, s: float, rng: np.random.Generator) -> np.ndarray:
    sigma = 3.0 * s
    return im if sigma < 0.1 else cv2.GaussianBlur(im, (0, 0), sigma)


def motion(im: np.ndarray, s: float, rng: np.random.Generator) -> np.ndarray:
    n = 1 + int(round(12 * s))
    if n < 2:
        return im
    k = np.zeros((n, n), np.float32)
    k[n // 2, :] = 1.0
    rot = cv2.getRotationMatrix2D(((n - 1) / 2, (n - 1) / 2), float(rng.uniform(0, 180)), 1.0)
    k = cv2.warpAffine(k, rot, (n, n))
    return cv2.filter2D(im, -1, k / max(float(k.sum()), 1e-6), borderType=cv2.BORDER_REFLECT)


def resolution(im: np.ndarray, s: float, rng: np.random.Generator) -> np.ndarray:
    f = 1.0 - 0.75 * s
    if f > 0.98:
        return im
    h, w = im.shape
    small = cv2.resize(im, (max(1, round(w * f)), max(1, round(h * f))), interpolation=cv2.INTER_AREA)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)


def jpeg(im: np.ndarray, s: float, rng: np.random.Generator) -> np.ndarray:
    q = int(round(95 - 85 * s))
    ok, buf = cv2.imencode(".jpg", im, [cv2.IMWRITE_JPEG_QUALITY, q])
    return cv2.imdecode(buf, cv2.IMREAD_GRAYSCALE) if ok else im


def noise(im: np.ndarray, s: float, rng: np.random.Generator) -> np.ndarray:
    sd = 25.0 * s
    if sd < 0.5:
        return im
    return np.clip(im + rng.normal(0, sd, im.shape), 0, 255).astype(np.uint8)


def fade(im: np.ndarray, s: float, rng: np.random.Generator) -> np.ndarray:
    x = im.astype(np.float32)
    m = float(x.mean())
    x = (m + (x - m) * (1 - 0.8 * s)) * (1 - 0.5 * s)
    return np.clip(x + 0.5, 0, 255).astype(np.uint8)


def degrade(im: np.ndarray, kind: str, s: float, rng: np.random.Generator) -> np.ndarray:
    """`im` degraded by `kind` with strength `s` in [0, 1]; strength 0 returns it unchanged."""
    if kind not in KINDS:
        raise ValueError(f"unknown degradation {kind!r}; one of {KINDS}")
    return im if s <= 0 else globals()[kind](im, float(s), rng)
