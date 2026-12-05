"""
Day 28 · Week 4 Project: MLP digit classifier in PyTorch

Trains a multi-layer perceptron on 8x8 handwritten digits, plots train vs
validation curves, then fixes the overfitting with dropout, weight decay and
early stopping. Runs on a GPU if there is one (Colab: Runtime > Change runtime
type > GPU), otherwise on the CPU.

    python mlp_digits.py
"""
import copy
import random
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.datasets import load_digits
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import train_test_split
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

HERE = Path(__file__).parent
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


# ------------------------------------------------------------
# Data
# ------------------------------------------------------------
def get_data(seed: int = 0, train_fraction: float = 0.3):
    """8x8 digit images -> train / val / test tensors.

    Only part of the data is used for training on purpose, so a big network
    has room to overfit and the fixes have something to fix.
    """
    X, y = load_digits(return_X_y=True)
    X = (X / 16.0).astype(np.float32)          # pixels are 0..16 -> scale to 0..1
    X_tr, X_rest, y_tr, y_rest = train_test_split(
        X, y, train_size=train_fraction, stratify=y, random_state=seed)
    X_val, X_te, y_val, y_te = train_test_split(
        X_rest, y_rest, test_size=0.5, stratify=y_rest, random_state=seed)
    to_t = lambda a, b: (torch.tensor(a), torch.tensor(b, dtype=torch.long))
    return to_t(X_tr, y_tr), to_t(X_val, y_val), to_t(X_te, y_te)


# ------------------------------------------------------------
# Model
# ------------------------------------------------------------
class MLP(nn.Module):
    def __init__(self, n_in: int = 64, hidden: int = 512, n_out: int = 10,
                 dropout: float = 0.0, batchnorm: bool = False):
        super().__init__()
        layers = []
        for a, b in [(n_in, hidden), (hidden, hidden)]:
            layers.append(nn.Linear(a, b))
            if batchnorm:
                layers.append(nn.BatchNorm1d(b))
            layers.append(nn.ReLU())
            if dropout:
                layers.append(nn.Dropout(dropout))
        layers.append(nn.Linear(hidden, n_out))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)          # raw scores (logits); CrossEntropyLoss adds softmax


# ------------------------------------------------------------
# Training
# ------------------------------------------------------------
@torch.no_grad()
def evaluate(model, X, y, loss_fn=nn.CrossEntropyLoss()):
    model.eval()
    logits = model(X.to(DEVICE))
    loss = loss_fn(logits, y.to(DEVICE)).item()
    acc = (logits.argmax(1).cpu() == y).float().mean().item()
    return loss, acc


def train(model, train_data, val_data, epochs=150, lr=1e-3, weight_decay=0.0,
          batch_size=32, patience=None):
    """Train and return (best model, history). patience=None means no early stopping."""
    model = model.to(DEVICE)
    loader = DataLoader(TensorDataset(*train_data), batch_size=batch_size, shuffle=True)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    loss_fn = nn.CrossEntropyLoss()
    hist = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}
    best_val, best_state, bad_epochs = float("inf"), None, 0

    for epoch in range(epochs):
        model.train()
        for xb, yb in loader:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            opt.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            opt.step()

        tl, ta = evaluate(model, *train_data)
        vl, va = evaluate(model, *val_data)
        for k, v in zip(hist, (tl, vl, ta, va)):
            hist[k].append(v)

        if vl < best_val:
            best_val, best_state, bad_epochs = vl, copy.deepcopy(model.state_dict()), 0
        else:
            bad_epochs += 1
            if patience is not None and bad_epochs >= patience:
                break

    if patience is not None:
        model.load_state_dict(best_state)      # keep the best epoch, not the last one
    return model, hist


# ------------------------------------------------------------
# Main experiment
# ------------------------------------------------------------
SETUPS = {
    "Baseline (no regularisation)": dict(model=dict(), train=dict()),
    "Dropout 0.3": dict(model=dict(dropout=0.3), train=dict()),
    "Weight decay 0.05": dict(model=dict(), train=dict(weight_decay=0.05)),
    "Dropout + WD + early stopping": dict(model=dict(dropout=0.3),
                                          train=dict(weight_decay=0.05, patience=15)),
}


def main():
    print(f"Device: {DEVICE}" + ("" if DEVICE == "cuda" else "  (on Colab pick a GPU runtime)"))
    train_data, val_data, test_data = get_data()
    print(f"Train {len(train_data[1])} · Val {len(val_data[1])} · Test {len(test_data[1])} images\n")

    results, histories, models = {}, {}, {}
    for name, cfg in SETUPS.items():
        set_seed(42)
        t0 = time.time()
        model, hist = train(MLP(**cfg["model"]), train_data, val_data, **cfg["train"])
        secs = time.time() - t0
        _, tr_acc = evaluate(model, *train_data)
        _, te_acc = evaluate(model, *test_data)
        gap = hist["val_loss"][-1] - min(hist["val_loss"])
        results[name] = dict(epochs=len(hist["val_loss"]), train=tr_acc,
                             val=max(hist["val_acc"]), test=te_acc,
                             best_val_loss=min(hist["val_loss"]),
                             final_val_loss=hist["val_loss"][-1], secs=secs)
        histories[name], models[name] = hist, model
        print(f"{name:32s} epochs {len(hist['val_loss']):3d} | train {tr_acc:.3f} | "
              f"test {te_acc:.3f} | val loss best {min(hist['val_loss']):.3f} "
              f"-> final {hist['val_loss'][-1]:.3f} (+{gap:.3f}) | {secs:.1f}s")

    # Save the final model (the .pt file is git-ignored)
    final = models["Dropout + WD + early stopping"]
    torch.save({"model_state": final.state_dict(), "config": {"dropout": 0.3}},
               HERE / "mlp_digits.pt")

    # Most confused digits for the final model
    final.eval()
    with torch.no_grad():
        preds = final(test_data[0].to(DEVICE)).argmax(1).cpu().numpy()
    cm = confusion_matrix(test_data[1].numpy(), preds)
    off = [(cm[i, j], i, j) for i in range(10) for j in range(10) if i != j and cm[i, j]]
    print("\nMost confused (true -> predicted):",
          ", ".join(f"{i}->{j} x{n}" for n, i, j in sorted(off, reverse=True)[:4]))

    plot(histories, cm)
    return results


def plot(histories, cm):
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
    base, fixed = histories["Baseline (no regularisation)"], histories["Dropout + WD + early stopping"]

    ax = axes[0]
    ax.plot(base["train_loss"], label="train", color="#0F766E")
    ax.plot(base["val_loss"], label="validation", color="#E4572E")
    ax.set_title("Baseline: train vs validation loss")
    ax.set_xlabel("epoch"); ax.set_ylabel("cross-entropy"); ax.set_yscale("log"); ax.legend()

    ax = axes[1]
    for name, h in histories.items():
        ax.plot(h["val_loss"], label=name)
    ax.set_title("Validation loss: all setups")
    ax.set_xlabel("epoch"); ax.set_yscale("log"); ax.legend(fontsize=8)

    ax = axes[2]
    ax.imshow(cm, cmap="Greens")
    for i in range(10):
        for j in range(10):
            if cm[i, j]:
                ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=8,
                        color="white" if cm[i, j] > cm.max() / 2 else "black")
    ax.set_xticks(range(10)); ax.set_yticks(range(10))
    ax.set_title("Final model: confusion matrix (test)")
    ax.set_xlabel("predicted"); ax.set_ylabel("true")

    fig.tight_layout()
    fig.savefig(HERE / "results.png", dpi=120)
    print("Saved results.png")


if __name__ == "__main__":
    main()
