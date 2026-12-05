"""
Day 33 · Data augmentation, small datasets, the sim-to-real gap

My robot's first training frames come from Gazebo (clean, perfect lighting),
but it has to work on a real camera (noise, blur, odd brightness). Here I copy
that situation with my synthetic shapes:

  "sim"  = clean shapes            -> what I train on (only 20 per class)
  "real" = noisy, blurry, darker   -> what the robot actually sees

1. torchvision augmentations, one at a time
2. Train without vs with augmentation, test on sim and on "real"
3. How much data does augmentation save?
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F
from torch import nn
from torchvision.transforms import v2

from shapes import SHAPES, make_dataset

HERE = Path(__file__).parent

# ------------------------------------------------------------
# Data: sim vs real
# ------------------------------------------------------------
X_sim_tr, y_sim_tr = make_dataset(SHAPES, 100, seed=1, noise=0.02)   # clean, like Gazebo
X_sim_te, y_sim_te = make_dataset(SHAPES, 100, seed=2, noise=0.02)


def make_real(X, seed=0):
    """What a cheap real camera does to the same scene."""
    g = torch.Generator().manual_seed(seed)
    X = v2.functional.gaussian_blur(X, kernel_size=3, sigma=0.9)          # slight focus blur
    contrast = 0.4 + 0.4 * torch.rand(len(X), 1, 1, 1, generator=g)       # dim / washed-out
    offset = 0.25 * torch.rand(len(X), 1, 1, 1, generator=g)
    X = X * contrast + offset
    X = X + 0.18 * torch.randn(X.shape, generator=g)                      # sensor noise
    return X.clamp(0, 1)


X_real_te, y_real_te = make_real(make_dataset(SHAPES, 100, seed=3, noise=0.02)[0], seed=3), \
    make_dataset(SHAPES, 100, seed=3, noise=0.02)[1]

# ------------------------------------------------------------
# 1. Augmentations
# ------------------------------------------------------------
print("=== 1. Augmentations ===")


class AddNoise(nn.Module):
    def __init__(self, std=0.15):
        super().__init__()
        self.std = std

    def forward(self, x):
        return (x + torch.rand(1) * self.std * torch.randn_like(x)).clamp(0, 1)


AUGS = {
    "flip": v2.RandomHorizontalFlip(p=1.0),
    "rotate ±20°": v2.RandomRotation(20),
    "shift + scale": v2.RandomAffine(degrees=0, translate=(0.1, 0.1), scale=(0.85, 1.15)),
    "brightness/contrast": v2.ColorJitter(brightness=0.5, contrast=0.6),
    "blur": v2.GaussianBlur(3, sigma=(0.1, 1.2)),
    "noise": AddNoise(0.25),
}
for name, aug in AUGS.items():
    print(f"  {name:20s} {aug.__class__.__name__}")

train_aug = v2.Compose([
    v2.RandomHorizontalFlip(),
    v2.RandomAffine(degrees=20, translate=(0.1, 0.1), scale=(0.85, 1.15)),
    v2.ColorJitter(brightness=0.5, contrast=0.6),
    v2.RandomApply([v2.GaussianBlur(3, sigma=(0.1, 1.2))], p=0.5),
    AddNoise(0.25),
])
print("Rule: only augment TRAINING data. Validation/test images stay untouched.")
print("Rule: an augmentation must keep the label true (flip a 'b' and it becomes a 'd'!).")


# ------------------------------------------------------------
# 2. Without vs with augmentation
# ------------------------------------------------------------
class CNN(nn.Module):
    def __init__(self, n_out=10):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(64, 64, 3, padding=1), nn.ReLU(),
            nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(64, n_out))

    def forward(self, x):
        return self.net(x)


def train(X, y, augment=None, epochs=60, seed=0):
    torch.manual_seed(seed)
    model = CNN()
    opt = torch.optim.Adam(model.parameters(), lr=3e-3)
    for _ in range(epochs):
        model.train()
        for idx in torch.randperm(len(X)).split(32):
            xb = X[idx]
            if augment is not None:
                xb = torch.stack([augment(img) for img in xb])   # a new random version every epoch
            opt.zero_grad()
            F.cross_entropy(model(xb), y[idx]).backward()
            opt.step()
    return model


def acc(model, X, y):
    model.eval()
    with torch.no_grad():
        return (model(X).argmax(1) == y).float().mean().item()


def subset(n_per_class, seed=0):
    g = torch.Generator().manual_seed(seed)
    idx = torch.cat([torch.where(y_sim_tr == c)[0][torch.randperm(100, generator=g)[:n_per_class]]
                     for c in range(len(SHAPES))])
    return X_sim_tr[idx], y_sim_tr[idx]


print("\n=== 2. 20 sim images per class: without vs with augmentation ===")
X20, y20 = subset(20)
results = {}
for name, aug in [("No augmentation", None), ("With augmentation", train_aug)]:
    model = train(X20, y20, augment=aug)
    results[name] = (acc(model, X_sim_te, y_sim_te), acc(model, X_real_te, y_real_te))
    s, r = results[name]
    print(f"{name:18s} sim test {s:.3f} | real test {r:.3f} | sim-to-real gap {s - r:+.3f}")

# ------------------------------------------------------------
# 3. Data size vs augmentation
# ------------------------------------------------------------
print("\n=== 3. How many images do I need? (accuracy on REAL test) ===")
sizes = [5, 10, 20, 50, 100]
curve = {"No augmentation": [], "With augmentation": []}
for n in sizes:
    Xn, yn = subset(n)
    for name, aug in [("No augmentation", None), ("With augmentation", train_aug)]:
        curve[name].append(acc(train(Xn, yn, augment=aug, epochs=max(30, 1200 // n)), X_real_te, y_real_te))
    print(f"{n:4d}/class: no aug {curve['No augmentation'][-1]:.3f} | aug {curve['With augmentation'][-1]:.3f}",
          flush=True)

# ------------------------------------------------------------
# Plot
# ------------------------------------------------------------
fig = plt.figure(figsize=(15, 7))
grid = fig.add_gridspec(2, 8)
torch.manual_seed(3)
img = X_sim_te[y_sim_te.tolist().index(SHAPES.index("triangle"))]
panels = [("sim (original)", img), ("real camera", make_real(img[None], seed=1)[0])] + \
         [(n, a(img)) for n, a in AUGS.items()]
for k, (title, im) in enumerate(panels):
    ax = fig.add_subplot(grid[0, k])
    ax.imshow(im[0], cmap="gray", vmin=0, vmax=1)
    ax.set_title(title, fontsize=9); ax.axis("off")

ax = fig.add_subplot(grid[1, :4])
names = list(results)
xs = torch.arange(len(names))
ax.bar(xs - 0.2, [results[n][0] for n in names], 0.4, label="sim test", color="#8FD3CB")
ax.bar(xs + 0.2, [results[n][1] for n in names], 0.4, label="real test", color="#0F766E")
for i, n in enumerate(names):
    ax.text(i - 0.2, results[n][0] + 0.01, f"{results[n][0]:.2f}", ha="center")
    ax.text(i + 0.2, results[n][1] + 0.01, f"{results[n][1]:.2f}", ha="center")
ax.set_xticks(xs); ax.set_xticklabels(names); ax.set_ylim(0, 1.1)
ax.set_title("20 sim images/class: the sim-to-real gap"); ax.legend(loc="lower right")

ax = fig.add_subplot(grid[1, 4:])
for (name, vals), c in zip(curve.items(), ["#999999", "#0F766E"]):
    ax.plot(sizes, vals, "o-", label=name, color=c)
ax.set_xscale("log"); ax.set_xticks(sizes); ax.set_xticklabels(sizes)
ax.set_xlabel("sim training images per class"); ax.set_ylabel("accuracy on real test")
ax.set_title("Augmentation vs more data"); ax.grid(alpha=0.3); ax.legend()
fig.tight_layout()
fig.savefig(HERE / "day33_augmentation.png", dpi=110)
print("\nSaved day33_augmentation.png")
