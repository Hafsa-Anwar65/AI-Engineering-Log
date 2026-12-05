"""
Day 29 · Week 4 review + labels & a proper train/val split for detection

1. Week 4 from memory: the full PyTorch training loop in a few lines
2. What a YOLO label file looks like
3. Make a small labelled dataset (synthetic, so it runs anywhere)
4. Check every label before training
5. Split images + labels into train/val and write data.yaml
"""
import random
import shutil
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw
from sklearn.datasets import load_digits
from torch import nn

HERE = Path(__file__).parent
WORK = HERE / "data" / "day29"          # data/ is git-ignored

# ------------------------------------------------------------
# 1. Week 4 review: the training loop from memory
# ------------------------------------------------------------
print("=== 1. Week 4 review ===")
torch.manual_seed(0)
X, y = load_digits(return_X_y=True)
X = torch.tensor(X / 16, dtype=torch.float32)
y = torch.tensor(y)
model = nn.Sequential(nn.Linear(64, 128), nn.ReLU(), nn.Linear(128, 10))
opt = torch.optim.Adam(model.parameters(), lr=1e-2)
loss_fn = nn.CrossEntropyLoss()

for epoch in range(30):
    opt.zero_grad()                     # 1. clear old gradients
    logits = model(X[:1400])            # 2. forward pass
    loss = loss_fn(logits, y[:1400])    # 3. loss
    loss.backward()                     # 4. backprop
    opt.step()                          # 5. update weights

model.eval()
with torch.no_grad():
    acc = (model(X[1400:]).argmax(1) == y[1400:]).float().mean().item()
print(f"30 full-batch steps -> held-out accuracy {acc:.3f}")

# ------------------------------------------------------------
# 2. YOLO label format
# ------------------------------------------------------------
# One .txt per image, one line per object:
#   class_id  x_center  y_center  width  height
# All four numbers are divided by the image width/height, so they are 0..1.
print("\n=== 2. YOLO label format ===")


def to_yolo(box_xyxy, img_w, img_h, cls=0):
    """Pixel box (x1, y1, x2, y2) -> YOLO line."""
    x1, y1, x2, y2 = box_xyxy
    cx, cy = (x1 + x2) / 2 / img_w, (y1 + y2) / 2 / img_h
    w, h = (x2 - x1) / img_w, (y2 - y1) / img_h
    return f"{cls} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}"


def from_yolo(line, img_w, img_h):
    """YOLO line -> (class, pixel box x1, y1, x2, y2)."""
    c, cx, cy, w, h = line.split()
    cx, w = float(cx) * img_w, float(w) * img_w
    cy, h = float(cy) * img_h, float(h) * img_h
    return int(c), (cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2)


line = to_yolo((100, 50, 160, 250), img_w=640, img_h=480)
print("person at x 100-160, y 50-250 in a 640x480 image ->", line)
print("and back ->", from_yolo(line, 640, 480))

# ------------------------------------------------------------
# 3. A small synthetic "people" dataset
# ------------------------------------------------------------
# Tall rectangles = people, on a noisy floor. My real EscortBot frames stay
# private; this lets the same pipeline run anywhere.
print("\n=== 3. Make a small labelled dataset ===")


def make_scene(rng, size=(320, 240), max_people=4):
    w, h = size
    bg = rng.integers(60, 120)
    arr = np.clip(rng.normal(bg, 12, (h, w, 3)), 0, 255).astype(np.uint8)
    img = Image.fromarray(arr)
    draw = ImageDraw.Draw(img)
    lines = []
    for _ in range(rng.integers(0, max_people + 1)):
        bw = int(rng.integers(18, 40))
        bh = int(bw * rng.uniform(2.2, 3.2))          # people are tall and thin
        x1 = int(rng.integers(0, w - bw))
        y1 = int(rng.integers(0, h - bh))
        colour = tuple(int(c) for c in rng.integers(150, 255, 3))
        draw.rectangle([x1, y1, x1 + bw, y1 + bh], fill=colour)
        draw.ellipse([x1 + bw // 4, y1 - bw // 2, x1 + 3 * bw // 4, y1], fill=colour)  # head
        lines.append(to_yolo((x1, max(0, y1 - bw // 2), x1 + bw, y1 + bh), w, h))
    return img, lines


if WORK.exists():
    shutil.rmtree(WORK)
raw_img, raw_lbl = WORK / "raw" / "images", WORK / "raw" / "labels"
raw_img.mkdir(parents=True)
raw_lbl.mkdir(parents=True)

rng = np.random.default_rng(29)
n_objects = 0
for i in range(60):
    img, lines = make_scene(rng)
    img.save(raw_img / f"frame_{i:03d}.jpg")
    (raw_lbl / f"frame_{i:03d}.txt").write_text("\n".join(lines))
    n_objects += len(lines)
print(f"60 images, {n_objects} people. Empty label file = image with nobody in it (still useful!).")

# One deliberately broken label, to show the checker catches it
(raw_lbl / "frame_007.txt").write_text("0 0.5 0.5 1.4 0.2\n")

# ------------------------------------------------------------
# 4. Check every label before training
# ------------------------------------------------------------
print("\n=== 4. Check labels ===")


def check_labels(img_dir: Path, lbl_dir: Path, n_classes: int = 1):
    problems = []
    for img_path in sorted(img_dir.glob("*.jpg")):
        lbl = lbl_dir / (img_path.stem + ".txt")
        if not lbl.exists():
            problems.append(f"{img_path.name}: no label file")
            continue
        for k, row in enumerate(lbl.read_text().split("\n")):
            if not row.strip():
                continue
            parts = row.split()
            if len(parts) != 5:
                problems.append(f"{lbl.name} line {k + 1}: expected 5 numbers")
                continue
            c, cx, cy, w, h = int(parts[0]), *map(float, parts[1:])
            if not 0 <= c < n_classes:
                problems.append(f"{lbl.name} line {k + 1}: class {c} out of range")
            if not all(0 <= v <= 1 for v in (cx, cy, w, h)):
                problems.append(f"{lbl.name} line {k + 1}: values must be 0..1")
            elif cx - w / 2 < -0.01 or cx + w / 2 > 1.01 or cy - h / 2 < -0.01 or cy + h / 2 > 1.01:
                problems.append(f"{lbl.name} line {k + 1}: box goes outside the image")
    return problems


problems = check_labels(raw_img, raw_lbl)
print("Problems found:", problems)
(raw_lbl / "frame_007.txt").write_text("")          # fix it: treat as an empty frame
print("After fixing:", check_labels(raw_img, raw_lbl) or "all labels OK ✅")

# ------------------------------------------------------------
# 5. Train/val split + data.yaml
# ------------------------------------------------------------
print("\n=== 5. Train/val split ===")


def split_dataset(img_dir: Path, lbl_dir: Path, out: Path, val_fraction=0.2, seed=42):
    """Copy images + labels into out/images/{train,val} and out/labels/{train,val}."""
    images = sorted(img_dir.glob("*.jpg"))
    random.Random(seed).shuffle(images)               # fixed seed = same split every time
    n_val = max(1, round(len(images) * val_fraction))
    splits = {"val": images[:n_val], "train": images[n_val:]}
    for name, files in splits.items():
        (out / "images" / name).mkdir(parents=True, exist_ok=True)
        (out / "labels" / name).mkdir(parents=True, exist_ok=True)
        for f in files:
            shutil.copy(f, out / "images" / name / f.name)
            shutil.copy(lbl_dir / (f.stem + ".txt"), out / "labels" / name / (f.stem + ".txt"))
    (out / "data.yaml").write_text(
        f"path: {out.resolve().as_posix()}\ntrain: images/train\nval: images/val\nnames:\n  0: person\n")
    return {k: len(v) for k, v in splits.items()}


counts = split_dataset(raw_img, raw_lbl, WORK / "dataset")
print("Split:", counts)
train_names = {p.name for p in (WORK / "dataset/images/train").glob("*.jpg")}
val_names = {p.name for p in (WORK / "dataset/images/val").glob("*.jpg")}
print("Overlap between train and val:", len(train_names & val_names), "(must be 0)")
print((WORK / "dataset" / "data.yaml").read_text())

# Real frames from one recording session are near-duplicates: split by
# SESSION (whole videos go to train or val), not by single frame, or the
# validation score is fake (Week 3 leakage lesson).
