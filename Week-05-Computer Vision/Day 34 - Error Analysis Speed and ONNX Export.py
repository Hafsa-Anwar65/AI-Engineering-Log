"""
Day 34 · Error analysis + speed: FPS on CPU, model size, exporting to ONNX

1. Train a small and a bigger CNN on my 10 shapes
2. Error analysis: confusion matrix, most confused pairs, confident mistakes
3. Speed: latency, FPS (batch 1 = a robot's camera), throughput (batch 32)
4. Model size: parameters and MB on disk
5. Export to ONNX, check the outputs match, run it with ONNX Runtime
"""
import tempfile
import time
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import confusion_matrix
from torch import nn

from shapes import SHAPES, make_dataset

HERE = Path(__file__).parent
warnings.filterwarnings("ignore", category=DeprecationWarning)
warnings.filterwarnings("ignore", category=FutureWarning)
torch.manual_seed(0)
torch.set_num_threads(max(1, torch.get_num_threads()))

# ------------------------------------------------------------
# 1. Two CNNs
# ------------------------------------------------------------
X_tr, y_tr = make_dataset(SHAPES, 200, seed=1)
X_te, y_te = make_dataset(SHAPES, 100, seed=2)


def make_cnn(width=16):
    w = width
    return nn.Sequential(
        nn.Conv2d(1, w, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(w, 2 * w, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(2 * w, 4 * w, 3, padding=1), nn.ReLU(),
        nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(4 * w, len(SHAPES)))


def train(model, epochs=20):
    opt = torch.optim.Adam(model.parameters(), lr=3e-3)
    for _ in range(epochs):
        model.train()
        for idx in torch.randperm(len(X_tr)).split(64):
            opt.zero_grad()
            F.cross_entropy(model(X_tr[idx]), y_tr[idx]).backward()
            opt.step()
    return model.eval()


print("=== 1. Training ===")
models = {}
for name, width in [("small CNN", 16), ("big CNN", 64)]:
    t0 = time.time()
    models[name] = train(make_cnn(width))
    with torch.no_grad():
        acc = (models[name](X_te).argmax(1) == y_te).float().mean().item()
    print(f"{name}: test accuracy {acc:.3f} (trained in {time.time() - t0:.0f}s)")

# ------------------------------------------------------------
# 2. Error analysis
# ------------------------------------------------------------
print("\n=== 2. Error analysis (small CNN) ===")
model = models["small CNN"]
with torch.no_grad():
    probs = model(X_te).softmax(1)
conf, pred = probs.max(1)
cm = confusion_matrix(y_te, pred, labels=range(len(SHAPES)))

per_class = cm.diagonal() / cm.sum(1)
print("Per-class accuracy:", ", ".join(f"{SHAPES[i]} {a:.2f}" for i, a in enumerate(per_class)))
pairs = sorted(((cm[i, j], SHAPES[i], SHAPES[j]) for i in range(10) for j in range(10) if i != j and cm[i, j]),
               reverse=True)
print("Most confused (true -> predicted):", ", ".join(f"{t}->{p} x{n}" for n, t, p in pairs[:4]))

wrong = torch.where(pred != y_te)[0]
worst = wrong[conf[wrong].argsort(descending=True)][:8]             # confident AND wrong
print(f"{len(wrong)} mistakes; the most confident wrong one was {conf[worst[0]]:.0%} sure")
print("Look at these images: are they labelling errors, hard cases, or a pattern the model misses?")

# ------------------------------------------------------------
# 3. Speed on CPU
# ------------------------------------------------------------
print("\n=== 3. Speed on CPU ===")


@torch.no_grad()
def benchmark(fn, x, runs=200, warmup=20):
    for _ in range(warmup):                       # first calls are slow (memory, caches)
        fn(x)
    t0 = time.perf_counter()
    for _ in range(runs):
        fn(x)
    return (time.perf_counter() - t0) / runs


speed = {}
one, batch = X_te[:1], X_te[:32]
for name, m in models.items():
    lat = benchmark(m, one)
    thr = 32 / benchmark(m, batch, runs=50)
    speed[name] = 1 / lat
    print(f"{name:9s} batch 1: {lat * 1000:.2f} ms = {1 / lat:,.0f} FPS | batch 32: {thr:,.0f} images/s")
print("A robot camera sends ONE frame at a time, so batch-1 latency is the number that matters.")

# ------------------------------------------------------------
# 4. Model size
# ------------------------------------------------------------
print("\n=== 4. Model size ===")
tmp = Path(tempfile.mkdtemp())
size = {}
for name, m in models.items():
    path = tmp / f"{name.replace(' ', '_')}.pt"
    torch.save(m.state_dict(), path)
    n = sum(p.numel() for p in m.parameters())
    size[name] = path.stat().st_size / 1e6
    print(f"{name:9s} {n:>9,} params · {size[name]:.2f} MB on disk (≈ params x 4 bytes in float32)")

# ------------------------------------------------------------
# 5. ONNX
# ------------------------------------------------------------
print("\n=== 5. Export to ONNX ===")
# ONNX = one file with the graph + weights that runs without PyTorch
# (ONNX Runtime, OpenCV DNN, TensorRT, phones...). Great for a robot.
onnx_path = tmp / "small_cnn.onnx"
try:
    torch.onnx.export(model, one, onnx_path, input_names=["image"], output_names=["logits"],
                      dynamic_axes={"image": {0: "batch"}, "logits": {0: "batch"}}, dynamo=False)
    import onnxruntime as ort

    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    onnx_out = session.run(None, {"image": batch.numpy()})[0]
    with torch.no_grad():
        torch_out = model(batch).numpy()
    print(f"ONNX file: {onnx_path.stat().st_size / 1e6:.2f} MB")
    print("Max difference PyTorch vs ONNX Runtime:", f"{np.abs(onnx_out - torch_out).max():.2e}",
          "-> same predictions:", bool((onnx_out.argmax(1) == torch_out.argmax(1)).all()))
    lat = benchmark(lambda x: session.run(None, {"image": x}), one.numpy())
    speed["ONNX small"] = 1 / lat
    print(f"ONNX Runtime batch 1: {lat * 1000:.2f} ms = {1 / lat:,.0f} FPS")
except Exception as err:
    print("pip install onnx onnxruntime to run this part |", type(err).__name__, err)

# ------------------------------------------------------------
# Plot
# ------------------------------------------------------------
fig = plt.figure(figsize=(17, 6))
outer = fig.add_gridspec(1, 3, width_ratios=[1.15, 1.5, 0.9], wspace=0.5)
ax = fig.add_subplot(outer[0])
ax.imshow(cm, cmap="Greens")
for i in range(10):
    for j in range(10):
        if cm[i, j]:
            ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=8,
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
ax.set_xticks(range(10)); ax.set_xticklabels(SHAPES, rotation=60, fontsize=8)
ax.set_yticks(range(10)); ax.set_yticklabels(SHAPES, fontsize=8)
ax.set_xlabel("predicted"); ax.set_ylabel("true"); ax.set_title("Confusion matrix (small CNN)")

inner = outer[1].subgridspec(2, 4, hspace=0.45)
for k, i in enumerate(worst.tolist()):
    ax = fig.add_subplot(inner[k // 4, k % 4])
    ax.imshow(X_te[i, 0], cmap="gray")
    ax.set_title(f"true {SHAPES[y_te[i]]}\npred {SHAPES[pred[i]]} {conf[i]:.0%}", fontsize=9, color="#B42318")
    ax.axis("off")

ax = fig.add_subplot(outer[2])
names = list(speed)
vals = [speed[n] for n in names]
ax.barh(names, vals, color=["#8FD3CB", "#999999", "#0F766E"][:len(names)])
for k, v in enumerate(vals):
    ax.text(v, k, f" {v:,.0f}", va="center", fontsize=9)
ax.set_xscale("log"); ax.set_xlim(100, max(vals) * 8)
ax.set_xlabel("FPS on CPU, batch 1 (log scale)"); ax.set_title("Speed")
fig.suptitle("Day 34 · confusion matrix, the most confident mistakes, and speed")
fig.savefig(HERE / "day34_error_analysis.png", dpi=110)
print("\nSaved day34_error_analysis.png")
