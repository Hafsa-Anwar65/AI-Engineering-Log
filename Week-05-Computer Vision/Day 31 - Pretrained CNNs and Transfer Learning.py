"""
Day 31 · Pretrained ResNet/EfficientNet, fine-tuning vs feature extraction, freezing layers

1. Loading a pretrained ResNet18 and swapping its head
2. Freezing: what is trainable in each strategy
3. A transfer-learning experiment that runs anywhere (my synthetic shapes):
   pretrain a CNN on 5 shapes, then reuse it for 5 new shapes with very few examples
"""
import copy
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F
from torch import nn
from torchvision import models

from shapes import SHAPES, make_dataset

HERE = Path(__file__).parent
count = lambda m, trainable=False: sum(p.numel() for p in m.parameters()
                                       if p.requires_grad or not trainable)

# ------------------------------------------------------------
# 1. A pretrained ResNet18
# ------------------------------------------------------------
print("=== 1. Pretrained ResNet18 ===")
try:
    resnet = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)   # ImageNet weights, ~45 MB once
    print("Loaded ImageNet weights")
except Exception as err:                                               # offline? same architecture
    resnet = models.resnet18(weights=None)
    print("No internet for the weights, using random ones to show the structure:", type(err).__name__)

print("Last layer:", resnet.fc)                      # Linear(512 -> 1000 ImageNet classes)
print("Preprocessing it expects: resize 256, crop 224, normalise with ImageNet mean/std")

N_CLASSES = 3                                        # e.g. person / robot / empty
resnet.fc = nn.Linear(resnet.fc.in_features, N_CLASSES)
print("New head:", resnet.fc)

# ------------------------------------------------------------
# 2. Feature extraction vs fine-tuning
# ------------------------------------------------------------
print("\n=== 2. Freezing ===")


def feature_extractor(model):
    """Freeze everything, then unfreeze only the new head."""
    for p in model.parameters():
        p.requires_grad = False
    for p in model.fc.parameters():
        p.requires_grad = True
    return model


def partial_finetune(model):
    """Head + the last block (layer4) learn; early layers stay frozen."""
    feature_extractor(model)
    for p in model.layer4.parameters():
        p.requires_grad = True
    return model


total = count(resnet)
for name, fn in [("Feature extraction", feature_extractor),
                 ("Fine-tune last block + head", partial_finetune),
                 ("Full fine-tuning", lambda m: m.requires_grad_(True))]:
    m = fn(copy.deepcopy(resnet))
    print(f"{name:28s} trains {count(m, True):>10,} of {total:,} weights "
          f"({100 * count(m, True) / total:.1f}%)")

with torch.no_grad():
    resnet.eval()
    print("Output for one 224x224 image:", resnet(torch.rand(1, 3, 224, 224)).shape)

# EfficientNet works the same way, only the head is called `classifier`:
#   effnet = models.efficientnet_b0(weights="DEFAULT")
#   effnet.classifier[1] = nn.Linear(effnet.classifier[1].in_features, N_CLASSES)

# ------------------------------------------------------------
# 3. Transfer learning experiment (runs offline)
# ------------------------------------------------------------
# My "ImageNet": 600 images each of 5 shapes (circle, square, triangle, plus, x).
# My small new task: 5 DIFFERENT shapes (diamond, star, ring, hbar, vbar)
# with only a handful of examples each.
print("\n=== 3. Transfer: 5 source shapes -> 5 new shapes ===")
SOURCE, TARGET = SHAPES[:5], SHAPES[5:]
X_src, y_src = make_dataset(SOURCE, 600, seed=1)
X_pool, y_pool = make_dataset(TARGET, 100, seed=2)      # where the few examples come from
X_test, y_test = make_dataset(TARGET, 200, seed=3)


class CNN(nn.Module):
    def __init__(self, n_out=5):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(64, 64, 3, padding=1), nn.ReLU(),
            nn.AdaptiveAvgPool2d(1), nn.Flatten())
        self.fc = nn.Linear(64, n_out)

    def forward(self, x):
        return self.fc(self.features(x))


def fit(model, X, y, epochs, lr):
    params = [p for p in model.parameters() if p.requires_grad]   # frozen ones are skipped
    opt = torch.optim.Adam(params, lr=lr)
    for _ in range(epochs):
        model.train()
        for idx in torch.randperm(len(X)).split(32):
            opt.zero_grad()
            F.cross_entropy(model(X[idx]), y[idx]).backward()
            opt.step()
    return model


def accuracy(model, X, y):
    model.eval()
    with torch.no_grad():
        return (model(X).argmax(1) == y).float().mean().item()


torch.manual_seed(0)
pretrained = fit(CNN(), X_src, y_src, epochs=15, lr=3e-3)
X_chk, y_chk = make_dataset(SOURCE, 100, seed=9)
print(f"Pretrained on {len(y_src)} source images -> {accuracy(pretrained, X_chk, y_chk):.3f} on new source images")


def run(strategy, n_per_class, seed):
    torch.manual_seed(seed)
    idx = torch.cat([torch.where(y_pool == c)[0][torch.randperm(100)[:n_per_class]] for c in range(5)])
    Xs, ys = X_pool[idx], y_pool[idx]
    if strategy == "From scratch":
        return accuracy(fit(CNN(), Xs, ys, epochs=60, lr=3e-3), X_test, y_test)
    model = copy.deepcopy(pretrained)
    model.fc = nn.Linear(model.fc.in_features, 5)               # new head for the new classes
    if strategy == "Feature extraction":
        for p in model.features.parameters():
            p.requires_grad = False                              # freeze the backbone
        model = fit(model, Xs, ys, epochs=60, lr=3e-3)
    else:                                                        # fine-tuning: all layers, smaller LR
        model = fit(model, Xs, ys, epochs=60, lr=1e-3)
    return accuracy(model, X_test, y_test)


STRATEGIES = ["From scratch", "Feature extraction", "Fine-tuning"]
SHOTS = [2, 5, 10, 25, 100]
results = {s: [] for s in STRATEGIES}
print(f"\nTest set: {len(y_test)} new-shape images (mean of 3 seeds)")
print(f"{'examples/class':>15} | " + " | ".join(f"{s:>18}" for s in STRATEGIES))
for n in SHOTS:
    row = []
    for s in STRATEGIES:
        acc = sum(run(s, n, seed) for seed in range(3)) / 3
        results[s].append(acc)
        row.append(acc)
    print(f"{n:>15} | " + " | ".join(f"{a:>18.3f}" for a in row), flush=True)

fig, axes = plt.subplots(1, 2, figsize=(13, 4.5), gridspec_kw={"width_ratios": [1, 1.3]})
ex_X, _ = make_dataset(SHAPES, 1, seed=5)
ax = axes[0]
ax.imshow(torch.cat([torch.cat(list(ex_X[i:i + 5, 0]), 1) for i in (0, 5)], 0), cmap="gray")
ax.set_title("source shapes (top) · new target shapes (bottom)"); ax.axis("off")
ax = axes[1]
for s, c in zip(STRATEGIES, ["#999999", "#0F766E", "#E4572E"]):
    ax.plot(SHOTS, results[s], "o-", label=s, color=c)
ax.set_xscale("log"); ax.set_xticks(SHOTS); ax.set_xticklabels(SHOTS)
ax.set_xlabel("training examples per new shape"); ax.set_ylabel("test accuracy")
ax.set_title("Reusing a CNN trained on other shapes")
ax.grid(alpha=0.3); ax.legend()
fig.tight_layout()
fig.savefig(HERE / "day31_transfer.png", dpi=120)
print("\nSaved day31_transfer.png")
