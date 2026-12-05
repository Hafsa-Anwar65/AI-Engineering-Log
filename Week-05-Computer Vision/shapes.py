"""
My small synthetic image dataset for Week 5 (used on Days 31, 33 and 34).

28x28 grey images of 10 shapes at random positions, sizes and angles, with
noise. It is made on the fly, so it needs no download and has no real people
in it, but it is hard enough that a CNN has to learn real features.
"""
import math

import numpy as np
import torch
from PIL import Image, ImageDraw

SHAPES = ["circle", "square", "triangle", "plus", "x",
          "diamond", "star", "ring", "hbar", "vbar"]


def _polygon(cx, cy, r, n, rot, star=False):
    k = 2 * n if star else n
    pts = []
    for i in range(k):
        rr = r * (0.45 if star and i % 2 else 1)
        a = rot + 2 * math.pi * i / k
        pts.append((cx + rr * math.cos(a), cy + rr * math.sin(a)))
    return pts


def draw_shape(rng: np.random.Generator, name: str, size: int = 28, noise: float = 0.25) -> np.ndarray:
    """One noisy image of a shape, values 0..1."""
    img = Image.new("L", (size, size), 0)
    d = ImageDraw.Draw(img)
    r = rng.uniform(6, 11)
    cx, cy = rng.uniform(r + 1, size - r - 1), rng.uniform(r + 1, size - r - 1)
    rot = rng.uniform(0, 2 * math.pi)
    w = int(rng.integers(2, 4))
    if name == "circle":
        d.ellipse([cx - r, cy - r, cx + r, cy + r], fill=255)
    elif name == "ring":
        d.ellipse([cx - r, cy - r, cx + r, cy + r], outline=255, width=w)
    elif name == "square":
        d.polygon(_polygon(cx, cy, r, 4, rot), fill=255)
    elif name == "diamond":
        d.polygon(_polygon(cx, cy, r, 4, math.pi / 4 + rng.uniform(-0.2, 0.2)), outline=255, width=w)
    elif name == "triangle":
        d.polygon(_polygon(cx, cy, r, 3, rot), fill=255)
    elif name == "star":
        d.polygon(_polygon(cx, cy, r, 5, rot, star=True), fill=255)
    elif name in ("plus", "x"):
        a = rot % (math.pi / 2) * 0.2 + (0 if name == "plus" else math.pi / 4)
        for t in (a, a + math.pi / 2):
            d.line([cx - r * math.cos(t), cy - r * math.sin(t),
                    cx + r * math.cos(t), cy + r * math.sin(t)], fill=255, width=w)
    elif name == "hbar":
        d.line([cx - r, cy, cx + r, cy], fill=255, width=w + 1)
    elif name == "vbar":
        d.line([cx, cy - r, cx, cy + r], fill=255, width=w + 1)
    a = np.asarray(img, dtype=np.float32) / 255
    return np.clip(a + rng.normal(0, noise, a.shape), 0, 1).astype(np.float32)


def make_dataset(classes, n_per_class: int, seed: int, noise: float = 0.25):
    """Returns X (N, 1, 28, 28) float tensor and y (N,) labels 0..len(classes)-1."""
    rng = np.random.default_rng(seed)
    X, y = [], []
    for ci, name in enumerate(classes):
        for _ in range(n_per_class):
            X.append(draw_shape(rng, name, noise=noise))
            y.append(ci)
    return torch.tensor(np.array(X))[:, None], torch.tensor(y)
