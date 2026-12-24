"""
Day 53 · Embeddings & cosine similarity, computed myself with NumPy

An embedding = a list of numbers for a piece of text, where similar meaning
-> nearby numbers. Two ways to get them here:

  - an embeddings SDK (OpenAI) if OPENAI_API_KEY is set: a big pretrained model
  - otherwise my own small model trained right here on 10,003 Banking77 questions
    (TF-IDF + SVD, a.k.a. LSA): no key, no download besides the dataset

Then everything else is NumPy by hand: cosine similarity, nearest neighbours,
and a test of how often the nearest question has the same intent.

    python "Day 53 - Embeddings and Cosine Similarity.py"
    OPENAI_API_KEY=sk-... python "Day 53 - Embeddings and Cosine Similarity.py"
"""
import csv
import os
import urllib.request
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.decomposition import PCA, TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer

HERE = Path(__file__).parent
DATA = HERE / "data"                      # git-ignored
URL = "https://raw.githubusercontent.com/PolyAI-LDN/task-specific-datasets/master/banking_data/{}.csv"


def load_banking77(split):
    DATA.mkdir(exist_ok=True)
    path = DATA / f"banking77_{split}.csv"
    if not path.exists():
        urllib.request.urlretrieve(URL.format(split), path)
    with open(path, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    return [r["text"] for r in rows], [r["category"] for r in rows]


train_x, train_y = load_banking77("train")
test_x, test_y = load_banking77("test")
print(f"Banking77: {len(train_x):,} train + {len(test_x):,} test questions, {len(set(train_y))} intents")


# ------------------------------------------------------------
# Embedding function: SDK if there's a key, else my own model
# ------------------------------------------------------------
def make_embedder():
    if os.environ.get("OPENAI_API_KEY"):
        try:
            from openai import OpenAI
            client = OpenAI()

            def embed(texts):
                out = []
                for i in range(0, len(texts), 512):                 # the API takes batches
                    r = client.embeddings.create(model="text-embedding-3-small", input=texts[i:i + 512])
                    out.extend(d.embedding for d in r.data)
                return np.array(out, dtype=np.float32)
            return embed, "OpenAI text-embedding-3-small (1536 numbers)"
        except Exception as err:
            print("SDK failed, using the local model:", type(err).__name__)

    tfidf = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)
    svd = TruncatedSVD(n_components=128, random_state=53)
    svd.fit(tfidf.fit_transform(train_x))

    def embed(texts):
        return svd.transform(tfidf.transform(texts)).astype(np.float32)
    return embed, "local LSA: TF-IDF words -> 128 numbers via SVD"


embed, name = make_embedder()
print("Embedding model:", name)
E_train = embed(train_x)
print("Each question ->", E_train.shape[1], "numbers. First 6 for", repr(train_x[0][:40]), ":",
      np.round(E_train[0][:6], 3))

# ------------------------------------------------------------
# Cosine similarity by hand
# ------------------------------------------------------------
print("\n=== Cosine similarity ===")


def cosine(a, b):
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))


pairs = [
    ("I lost my card", "My card is missing"),
    ("I lost my card", "Someone stole my card"),
    ("I lost my card", "What is the exchange rate?"),
    ("How do I top up my account?", "I want to add money to my account"),
    ("Why was I charged a fee?", "There is an extra charge on my statement"),
]
for a, b in pairs:
    ea, eb = embed([a, b])
    print(f"  {cosine(ea, eb):+.2f}  {a!r} vs {b!r}")
print("cos = 1 same direction (same meaning), 0 unrelated, -1 opposite. Length doesn't matter, only direction.")

# ------------------------------------------------------------
# Nearest neighbours = semantic search
# ------------------------------------------------------------
print("\n=== Nearest neighbours (search by meaning) ===")
norm_train = E_train / np.linalg.norm(E_train, axis=1, keepdims=True).clip(1e-9)


def search(query, k=3):
    q = embed([query])[0]
    q = q / max(np.linalg.norm(q), 1e-9)
    sims = norm_train @ q                     # cosine with ALL 10k questions in one line
    top = np.argsort(-sims)[:k]
    return [(float(sims[i]), train_x[i], train_y[i]) for i in top]


for query in ["my card got swallowed by the machine", "can I get money back for something I bought",
              "mera card kho gaya hai"]:
    print(f"Query: {query!r}")
    for s, text, intent in search(query):
        print(f"   {s:.2f}  {text[:60]!r:64s} [{intent}]")

# ------------------------------------------------------------
# How good are these embeddings? 1-nearest-neighbour on the test set
# ------------------------------------------------------------
E_test = embed(test_x)
norm_test = E_test / np.linalg.norm(E_test, axis=1, keepdims=True).clip(1e-9)
sims = norm_test @ norm_train.T
nn_idx = sims.argmax(1)
acc = np.mean([train_y[j] == y for j, y in zip(nn_idx, test_y)])
top5 = np.argsort(-sims, axis=1)[:, :5]
hit5 = np.mean([y in {train_y[j] for j in row} for row, y in zip(top5, test_y)])
print(f"\nNearest train question has the right intent: {acc:.1%} (top-5 contains it: {hit5:.1%}) "
      f"of {len(test_x):,} test questions. Random guess: {1 / 77:.1%}")

# dot product vs cosine: same ranking only if the vectors are normalised
raw = E_test[:200] @ E_train.T
same = np.mean(raw.argmax(1) == nn_idx[:200])
print(f"Raw dot product picks the same neighbour as cosine for {same:.0%} of queries "
      "(long vectors win dot products, so normalise first)")

# ------------------------------------------------------------
# Picture: 6 intents squashed to 2-D
# ------------------------------------------------------------
show = ["card_arrival", "lost_or_stolen_card", "exchange_rate", "top_up_failed", "atm_support", "Refund_not_showing_up"]
idx = [i for i, y in enumerate(train_y) if y in show]
pts = PCA(2, random_state=0).fit_transform(norm_train[idx])
fig, ax = plt.subplots(figsize=(8, 6))
for intent, c in zip(show, ["#0F766E", "#E4572E", "#3A86FF", "#F7B32B", "#8338EC", "#999999"]):
    m = [k for k, i in enumerate(idx) if train_y[i] == intent]
    ax.scatter(pts[m, 0], pts[m, 1], s=8, alpha=0.6, color=c, label=intent)
ax.legend(markerscale=3, fontsize=9)
ax.set_title("Banking77 questions as embeddings (PCA to 2-D): similar intents land close together")
ax.set_xticks([]); ax.set_yticks([])
fig.tight_layout()
fig.savefig(HERE / "day53_embeddings.png", dpi=110)
print("Saved day53_embeddings.png")
