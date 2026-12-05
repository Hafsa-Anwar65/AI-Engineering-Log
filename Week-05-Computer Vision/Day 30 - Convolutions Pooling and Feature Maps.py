"""
Day 30 · Convolutions, filters, pooling, feature maps: why CNNs work

1. A convolution by hand in NumPy (and the same answer from PyTorch)
2. Filters that find edges
3. Output size formula: padding & stride
4. Max pooling
5. Parameters: CNN vs MLP
6. A small CNN vs an MLP on digits, and what its feature maps look like
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from torch import nn

HERE = Path(__file__).parent
torch.manual_seed(0)

# ------------------------------------------------------------
# 1. Convolution by hand
# ------------------------------------------------------------
print("=== 1. Convolution by hand ===")


def conv2d(image: np.ndarray, kernel: np.ndarray, stride: int = 1, padding: int = 0):
    """Slide the kernel over the image; each output = sum(patch * kernel)."""
    if padding:
        image = np.pad(image, padding)
    kh, kw = kernel.shape
    out_h = (image.shape[0] - kh) // stride + 1
    out_w = (image.shape[1] - kw) // stride + 1
    out = np.zeros((out_h, out_w))
    for i in range(out_h):
        for j in range(out_w):
            patch = image[i * stride:i * stride + kh, j * stride:j * stride + kw]
            out[i, j] = np.sum(patch * kernel)
    return out


img = np.array([[0, 0, 0, 9, 9, 9],
                [0, 0, 0, 9, 9, 9],
                [0, 0, 0, 9, 9, 9],
                [0, 0, 0, 9, 9, 9]], dtype=float)
vertical_edge = np.array([[-1, 0, 1],
                          [-1, 0, 1],
                          [-1, 0, 1]], dtype=float)
mine = conv2d(img, vertical_edge)
print("Image: dark left half, bright right half")
print("Vertical-edge filter output (big numbers = edge found):\n", mine)

# PyTorch's conv2d is really cross-correlation (no kernel flip), same as mine
theirs = F.conv2d(torch.tensor(img)[None, None], torch.tensor(vertical_edge)[None, None])
print("Same as PyTorch:", np.allclose(mine, theirs[0, 0].numpy()))

# ------------------------------------------------------------
# 2. Edge filters on a real digit
# ------------------------------------------------------------
print("\n=== 2. Filters on a digit ===")
digits = load_digits()
digit = digits.images[0]                              # a "0", 8x8
sobel_x = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=float)
sobel_y = sobel_x.T
blur = np.ones((3, 3)) / 9
filtered = {name: conv2d(digit, k, padding=1)
            for name, k in [("vertical edges", sobel_x), ("horizontal edges", sobel_y), ("blur", blur)]}
for name, out in filtered.items():
    print(f"{name:17s} -> output {out.shape}, strongest response {np.abs(out).max():.1f}")
print("A CNN LEARNS its own filters like these instead of me hand-writing them.")

# ------------------------------------------------------------
# 3. Output size
# ------------------------------------------------------------
print("\n=== 3. Output size = (W - K + 2P) / S + 1 ===")
for W, K, P, S in [(8, 3, 0, 1), (8, 3, 1, 1), (32, 3, 1, 2), (224, 7, 3, 2)]:
    formula = (W - K + 2 * P) // S + 1
    actual = nn.Conv2d(1, 1, K, stride=S, padding=P)(torch.zeros(1, 1, W, W)).shape[-1]
    print(f"W={W:3d} K={K} P={P} S={S} -> {formula:3d}  (PyTorch: {actual})")
print("padding = K//2 with stride 1 keeps the size the same ('same' padding)")

# ------------------------------------------------------------
# 4. Max pooling
# ------------------------------------------------------------
print("\n=== 4. Max pooling ===")
fm = torch.tensor([[1., 3, 2, 0],
                   [4, 6, 1, 1],
                   [0, 2, 9, 5],
                   [1, 1, 3, 7]])
print("4x4 feature map -> 2x2 max-pool:\n", F.max_pool2d(fm[None, None], 2)[0, 0].numpy())
print("Keeps the strongest response in each 2x2 window: smaller map, small shifts don't matter")

# ------------------------------------------------------------
# 5. Parameters: CNN vs MLP
# ------------------------------------------------------------
print("\n=== 5. Parameter count ===")
n_params = lambda m: sum(p.numel() for p in m.parameters())
dense = nn.Linear(224 * 224 * 3, 64)
conv = nn.Conv2d(3, 64, kernel_size=3)
print(f"Dense layer, 224x224 RGB image -> 64 units: {n_params(dense):>12,} weights")
print(f"Conv layer, 64 filters of 3x3x3:            {n_params(conv):>12,} weights")
print("Same small filter is reused at every position = weight sharing")

# ------------------------------------------------------------
# 6. CNN vs MLP on digits
# ------------------------------------------------------------
print("\n=== 6. Small CNN vs MLP on digits ===")
X = torch.tensor(digits.images / 16, dtype=torch.float32)[:, None]   # (N, 1, 8, 8)
y = torch.tensor(digits.target)
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.3, stratify=y, random_state=0)


class SmallCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 16, 3, padding=1), nn.ReLU(),     # 16 x 8 x 8
            nn.MaxPool2d(2),                               # 16 x 4 x 4
            nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(),    # 32 x 4 x 4
            nn.MaxPool2d(2),                               # 32 x 2 x 2
        )
        self.head = nn.Linear(32 * 2 * 2, 10)

    def forward(self, x):
        return self.head(self.features(x).flatten(1))


def fit(model, X_tr, y_tr, X_te, y_te, epochs=40):
    opt = torch.optim.Adam(model.parameters(), lr=3e-3)
    for _ in range(epochs):
        model.train()
        for idx in torch.randperm(len(X_tr)).split(64):
            opt.zero_grad()
            F.cross_entropy(model(X_tr[idx]), y_tr[idx]).backward()
            opt.step()
    model.eval()
    with torch.no_grad():
        return (model(X_te).argmax(1) == y_te).float().mean().item()


torch.manual_seed(0)
cnn = SmallCNN()
mlp = nn.Sequential(nn.Flatten(), nn.Linear(64, 128), nn.ReLU(), nn.Linear(128, 10))
for name, model in [("MLP", mlp), ("CNN", cnn)]:
    acc = fit(model, X_tr, y_tr, X_te, y_te)
    print(f"{name}: {n_params(model):6,} params -> test accuracy {acc:.3f}")


# Shift test: move every test digit 1 pixel to the right
def shift_right(x):
    return torch.cat([torch.zeros_like(x[..., :1]), x[..., :-1]], dim=-1)


with torch.no_grad():
    for name, model in [("MLP", mlp), ("CNN", cnn)]:
        acc = (model(shift_right(X_te)).argmax(1) == y_te).float().mean().item()
        print(f"{name} on digits shifted 1 pixel right: {acc:.3f}")

# ------------------------------------------------------------
# Plot: hand filters + learned filters + feature maps
# ------------------------------------------------------------
sample = X_te[0:1]
with torch.no_grad():
    maps = cnn.features[1](cnn.features[0](sample))[0]      # after conv1 + ReLU: 16 x 8 x 8
filters = cnn.features[0].weight.detach()[:, 0]            # 16 learned 3x3 filters

fig = plt.figure(figsize=(14, 7))
grid = fig.add_gridspec(3, 8)
ax = fig.add_subplot(grid[0, 0]); ax.imshow(digit, cmap="gray"); ax.set_title("digit"); ax.axis("off")
for k, (name, out) in enumerate(filtered.items()):
    ax = fig.add_subplot(grid[0, 1 + k]); ax.imshow(out, cmap="RdBu_r"); ax.set_title(name, fontsize=9); ax.axis("off")
ax = fig.add_subplot(grid[0, 5]); ax.imshow(sample[0, 0], cmap="gray"); ax.set_title(f"CNN input ({y_te[0].item()})"); ax.axis("off")
for k in range(8):
    ax = fig.add_subplot(grid[1, k]); ax.imshow(filters[k], cmap="RdBu_r"); ax.set_title(f"learned filter {k}", fontsize=8); ax.axis("off")
    ax = fig.add_subplot(grid[2, k]); ax.imshow(maps[k], cmap="viridis"); ax.set_title(f"feature map {k}", fontsize=8); ax.axis("off")
fig.suptitle("Day 30 · hand-made filters (top), learned filters and their feature maps (bottom)")
fig.tight_layout()
fig.savefig(HERE / "day30_feature_maps.png", dpi=110)
print("\nSaved day30_feature_maps.png")
