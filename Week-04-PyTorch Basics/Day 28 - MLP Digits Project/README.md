# 🔢 MLP Digit Classifier · Week 4 Project

A multi-layer perceptron in **PyTorch** that reads 8x8 handwritten digits, with train vs validation curves and a fix for overfitting. Runs on a GPU when there is one (Google Colab) and on the CPU otherwise. Part of my [AI Engineering Log](../../README.md).

![Results](./results.png)

## 📊 Results (629 unseen test digits)

| Setup | Epochs | Train acc | Test acc | Val loss: best → final | Time (CPU) |
|---|:-:|:-:|:-:|:-:|:-:|
| Baseline (no regularisation) | 150 | 1.000 | 0.979 | 0.161 → 0.202 | 9.3s |
| Dropout 0.3 | 150 | 1.000 | **0.984** | 0.151 → 0.193 | 6.1s |
| Weight decay 0.05 | 150 | 1.000 | 0.978 | 0.159 → 0.185 | 5.2s |
| **Dropout + weight decay + early stopping** | **34** | 0.998 | **0.984** | **0.150 → 0.150** | **1.2s** |

### What the curves show

- The baseline's **train loss keeps falling** (down to 0.0001) while its **validation loss bottoms out around epoch 25 and then climbs**: it is memorising the 539 training digits.
- Dropout and weight decay slow that climb down. Early stopping removes it: it watches validation loss, stops after 15 epochs without improvement and **keeps the best epoch**.
- The final model matches the best test accuracy, trains **8x faster** and ends at its lowest validation loss.

### Where it struggles

Only 10 of 629 test digits are wrong. The most common mix-up is **8 → 1** (twice): a thin, slanted 8 in an 8x8 grid really does look like a 1.

## 🧠 How it works

1. **Data:** scikit-learn's 1,797 digit images, pixels scaled to 0–1. Only 30% used for training on purpose, so there is overfitting to fix
2. **Model:** `64 → 512 → 512 → 10` with ReLU, optional dropout / batchnorm
3. **Training loop:** AdamW, cross-entropy, mini-batches of 32, validation after every epoch
4. **Early stopping:** keeps a copy of the best weights and restores them at the end
5. **Saving:** `state_dict` + config in `mlp_digits.pt` (git-ignored)

## 🧩 Week 4 concepts used

| Day | Concept | Where |
|:-:|---|---|
| 23 | Layers, ReLU, softmax (inside cross-entropy) | `MLP` |
| 25 | Tensors, `Dataset`/`DataLoader`, devices | `get_data()`, `DEVICE` |
| 26 | Training loop, AdamW | `train()` |
| 27 | Seeds, dropout, batchnorm, early stopping, save/load | `set_seed()`, `train(patience=...)` |

## ▶️ Run it

```bash
pip install torch scikit-learn matplotlib pytest
python mlp_digits.py
python -m pytest -v        # 4 tests
```

**On Google Colab (GPU):** upload `mlp_digits.py`, choose *Runtime → Change runtime type → T4 GPU*, then run `!python mlp_digits.py`. It prints `Device: cuda`. On a dataset this small the GPU is not faster; it pays off from Week 5 on with images and CNNs.

## 📁 Files

| File | What it is |
|---|---|
| `mlp_digits.py` | Data, model, training with early stopping, experiments, plots |
| `test_mlp_digits.py` | 4 fast tests |
| `results.png` | Loss curves + confusion matrix |
