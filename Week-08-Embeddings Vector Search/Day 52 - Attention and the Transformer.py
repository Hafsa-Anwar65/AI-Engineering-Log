"""
Day 52 · Attention & the transformer (Q, K, V) at concept level

1. Attention by hand in NumPy: Q, K, V, scores, softmax, weighted sum
2. Same numbers as PyTorch's scaled_dot_product_attention
3. Why divide by sqrt(d)?
4. Causal mask: a chat model can't look at future words
5. Multi-head attention and one full transformer block, with shapes
6. A picture: which word looks at which

    python "Day 52 - Attention and the Transformer.py"
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

HERE = Path(__file__).parent
rng = np.random.default_rng(52)


def softmax(x, axis=-1):
    e = np.exp(x - x.max(axis=axis, keepdims=True))
    return e / e.sum(axis=axis, keepdims=True)


# ------------------------------------------------------------
# 1. Attention by hand
# ------------------------------------------------------------
# Hand-made 4-number "meanings" so the result is readable:
#   [money, card, place, action]
words = ["withdraw", "cash", "from", "the", "atm"]
X = np.array([
    [0.9, 0.1, 0.0, 1.0],     # withdraw: money + action
    [1.0, 0.0, 0.0, 0.0],     # cash: money
    [0.0, 0.0, 0.3, 0.1],     # from: little meaning
    [0.0, 0.0, 0.1, 0.0],     # the: almost nothing
    [0.8, 0.6, 1.0, 0.0],     # atm: money + card + place
])
d = X.shape[1]

# Each word makes 3 vectors with 3 learned matrices (here: random, as before training)
Wq, Wk, Wv = (rng.normal(0, 0.6, (d, d)) for _ in range(3))
Q, K, V = X @ Wq, X @ Wk, X @ Wv     # Query: what am I looking for? Key: what do I offer? Value: what I pass on

print("=== 1. Attention by hand ===")
print("X (5 words x 4 numbers) -> Q, K, V each", Q.shape)
scores = Q @ K.T / np.sqrt(d)         # how well each query matches each key
weights = softmax(scores)             # each row adds up to 1
out = weights @ V                     # each word = weighted mix of all words' values
print("Attention weights (row = word looking, column = word looked at):")
print("            " + "".join(f"{w:>9s}" for w in words))
for w, row in zip(words, weights):
    print(f"  {w:9s} " + "".join(f"{v:9.2f}" for v in row))
print("Every row sums to", np.round(weights.sum(1), 6))

# ------------------------------------------------------------
# 2. Check against PyTorch
# ------------------------------------------------------------
torch_out = F.scaled_dot_product_attention(*(torch.tensor(m)[None] for m in (Q, K, V)))[0].numpy()
print("\n=== 2. Same as PyTorch:", np.allclose(out, torch_out), "===")

# ------------------------------------------------------------
# 3. Why sqrt(d)?
# ------------------------------------------------------------
print("\n=== 3. Why divide by sqrt(d) ===")
for dim in (4, 64, 512):
    q, k = rng.normal(size=(1000, dim)), rng.normal(size=(1000, dim))
    raw = (q * k).sum(1)
    w_raw = softmax(np.stack([raw[:10]]))[0]
    w_scaled = softmax(np.stack([raw[:10] / np.sqrt(dim)]))[0]
    print(f"d={dim:3d}: dot products spread {raw.std():5.1f} -> softmax top weight "
          f"{w_raw.max():.2f} unscaled vs {w_scaled.max():.2f} scaled")
print("Without scaling, big vectors make softmax pick ONE word (weight ~1) and gradients vanish.")

# ------------------------------------------------------------
# 4. Causal mask
# ------------------------------------------------------------
print("\n=== 4. Causal mask (GPT-style) ===")
mask = np.triu(np.ones((5, 5), dtype=bool), k=1)        # True above the diagonal = the future
masked = np.where(mask, -np.inf, scores)
causal = softmax(masked)
print("'withdraw' can only see itself:", np.round(causal[0], 2))
print("'atm' can see everything before it:", np.round(causal[4], 2))
torch_causal = F.scaled_dot_product_attention(*(torch.tensor(m)[None] for m in (Q, K, V)), is_causal=True)[0]
print("Same as PyTorch is_causal=True:", np.allclose(causal @ V, torch_causal.numpy()))

# ------------------------------------------------------------
# 5. Multi-head + a transformer block
# ------------------------------------------------------------
print("\n=== 5. Multi-head attention + transformer block ===")


class Block(nn.Module):
    """One GPT-style block: attention + feed-forward, each with a residual and LayerNorm."""

    def __init__(self, d_model=64, heads=4):
        super().__init__()
        self.ln1, self.ln2 = nn.LayerNorm(d_model), nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(d_model, heads, batch_first=True)
        self.ff = nn.Sequential(nn.Linear(d_model, 4 * d_model), nn.GELU(), nn.Linear(4 * d_model, d_model))

    def forward(self, x):
        n = x.shape[1]
        causal = torch.triu(torch.ones(n, n, dtype=torch.bool), 1)
        h = self.ln1(x)
        a, w = self.attn(h, h, h, attn_mask=causal, average_attn_weights=False)
        x = x + a                                   # residual: add, don't replace
        x = x + self.ff(self.ln2(x))
        return x, w


torch.manual_seed(0)
vocab, d_model, n_tokens = 1000, 64, 7
embed = nn.Embedding(vocab, d_model)
pos = nn.Embedding(32, d_model)                     # attention has no idea of order: add positions
block = Block(d_model)
ids = torch.randint(0, vocab, (1, n_tokens))
x = embed(ids) + pos(torch.arange(n_tokens))[None]
y, w = block(x)
print(f"token ids {tuple(ids.shape)} -> embeddings {tuple(x.shape)} -> block output {tuple(y.shape)}")
print(f"attention weights per head: {tuple(w.shape)}  (batch, heads, tokens, tokens)")
print(f"one block = {sum(p.numel() for p in block.parameters()):,} weights; "
      "GPT-style models stack dozens of these, with d_model in the thousands")

# ------------------------------------------------------------
# 6. Picture
# ------------------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
for ax, wts, title in [(axes[0], weights, "Full attention (encoder / BERT-style)"),
                       (axes[1], causal, "Causal attention (GPT-style)")]:
    ax.imshow(wts, cmap="Greens", vmin=0, vmax=1)
    for i in range(5):
        for j in range(5):
            ax.text(j, i, f"{wts[i, j]:.2f}", ha="center", va="center", fontsize=9,
                    color="white" if wts[i, j] > 0.5 else "black")
    ax.set_xticks(range(5)); ax.set_xticklabels(words)
    ax.set_yticks(range(5)); ax.set_yticklabels(words)
    ax.set_xlabel("looked at (key)"); ax.set_ylabel("looking (query)"); ax.set_title(title)
fig.suptitle("Day 52 · attention weights before training (random Q, K, V matrices)")
fig.tight_layout()
fig.savefig(HERE / "day52_attention.png", dpi=110)
print("\nSaved day52_attention.png")
