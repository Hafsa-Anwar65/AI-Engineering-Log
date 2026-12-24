"""
Day 54 · Vector databases: FAISS, Chroma, pgvector; HNSW at concept level

1. Brute force: cosine with every vector (exact, but slow when there are millions)
2. FAISS: exact index vs HNSW vs IVF, on 200,000 vectors: speed vs recall
3. Chroma: a vector database with metadata filters, saved to disk
4. pgvector: the same idea inside Postgres (SQL shown)

    pip install faiss-cpu chromadb
    python "Day 54 - Vector Databases FAISS Chroma HNSW.py"
"""
import csv
import logging
import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")          # fair timing: one CPU core for everyone
import time
import urllib.request
from pathlib import Path

import faiss
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer

logging.getLogger("chromadb").setLevel(logging.ERROR)
HERE = Path(__file__).parent
DATA = HERE / "data"
URL = "https://raw.githubusercontent.com/PolyAI-LDN/task-specific-datasets/master/banking_data/{}.csv"
rng = np.random.default_rng(54)
faiss.omp_set_num_threads(1)              # fair timing: one CPU core for everyone


def load(split):
    DATA.mkdir(exist_ok=True)
    p = DATA / f"banking77_{split}.csv"
    if not p.exists():
        urllib.request.urlretrieve(URL.format(split), p)
    rows = list(csv.DictReader(open(p, encoding="utf-8")))
    return [r["text"] for r in rows], [r["category"] for r in rows]


def normalise(m):
    return (m / np.linalg.norm(m, axis=1, keepdims=True).clip(1e-9)).astype(np.float32)


# ------------------------------------------------------------
# A big, realistic-ish collection: 200,000 vectors in 128-D, in 2,000 overlapping topic clusters
# ------------------------------------------------------------
N, D, Q = 200_000, 128, 500
centres = rng.normal(size=(2_000, D))
base = normalise(centres[rng.integers(0, 2_000, N)] + 1.2 * rng.normal(size=(N, D)))
queries = normalise(centres[rng.integers(0, 2_000, Q)] + 1.2 * rng.normal(size=(Q, D)))
K = 10

# ------------------------------------------------------------
# 1. Brute force with NumPy
# ------------------------------------------------------------
print(f"=== 1. Brute force over {N:,} vectors ===")
t0 = time.perf_counter()
truth = np.argsort(-(queries @ base.T), axis=1)[:, :K]       # the exact top-10 for every query
brute_ms = (time.perf_counter() - t0) / Q * 1000
print(f"NumPy: {brute_ms:.2f} ms per query (and this grows with every vector added)")


def recall(found):
    return np.mean([len(set(f) & set(t)) / K for f, t in zip(found, truth)])


def bench(index, label, **search_params):
    for k, v in search_params.items():
        setattr(index if not hasattr(index, "hnsw") or k != "efSearch" else index.hnsw, k, v)
    index.search(queries[:20], K)                                 # warm-up
    t0 = time.perf_counter()
    _, found = index.search(queries, K)
    ms = (time.perf_counter() - t0) / Q * 1000
    r = recall(found)
    print(f"  {label:34s} {ms:6.3f} ms/query   recall@10 {r:.3f}")
    return ms, r


# ------------------------------------------------------------
# 2. FAISS
# ------------------------------------------------------------
print("\n=== 2. FAISS ===")
results = {}

flat = faiss.IndexFlatIP(D)               # IP = inner product = cosine, because vectors are normalised
flat.add(base)
results["Flat (exact)"] = [bench(flat, "IndexFlatIP (exact)")]

t0 = time.perf_counter()
hnsw = faiss.IndexHNSWFlat(D, 32, faiss.METRIC_INNER_PRODUCT)   # M=32 links per node
hnsw.hnsw.efConstruction = 80
hnsw.add(base)
print(f"  (HNSW graph built in {time.perf_counter() - t0:.0f} s)")
results["HNSW"] = [bench(hnsw, f"IndexHNSWFlat efSearch={ef}", efSearch=ef) for ef in (8, 16, 32, 64, 128)]

t0 = time.perf_counter()
quant = faiss.IndexFlatIP(D)
ivf = faiss.IndexIVFFlat(quant, D, 1024, faiss.METRIC_INNER_PRODUCT)   # 1,024 buckets
ivf.train(base[:50_000])
ivf.add(base)
print(f"  (IVF trained + filled in {time.perf_counter() - t0:.0f} s)")
results["IVF"] = [bench(ivf, f"IndexIVFFlat nprobe={p}", nprobe=p) for p in (1, 4, 16, 64)]

print("""
HNSW in one picture: a multi-floor map of shortcuts.
  - Top floor: a few vectors with long links (motorways between cities)
  - Lower floors: more vectors, shorter links; the bottom floor has every vector
  - A search starts at the top, hops greedily towards the query, goes down a floor, repeats
  - efSearch = how many candidates it keeps while hopping: bigger = better recall, slower
IVF: put vectors in buckets around 1,024 centres; search only the nprobe closest buckets.""")

fig, ax = plt.subplots(figsize=(7.5, 4.8))
ax.scatter(*zip(*results["Flat (exact)"]), s=90, marker="*", color="black", label="Flat (exact)", zorder=3)
for name, c in (("HNSW", "#0F766E"), ("IVF", "#E4572E")):
    ms, r = zip(*results[name])
    ax.plot(ms, r, "o-", color=c, label=name)
ax.axvline(brute_ms, color="#999999", ls="--", lw=1)
ax.text(brute_ms, 0.67, "NumPy brute force ", color="#777777", fontsize=8, ha="right")
ax.set_xscale("log"); ax.set_xlabel("ms per query (1 CPU core, log scale)"); ax.set_ylabel("recall@10")
ax.set_ylim(0.65, 1.02)
ax.set_title(f"{N:,} vectors, 128-D: speed vs accuracy")
ax.grid(alpha=0.3); ax.legend(loc="lower left")
fig.tight_layout()
fig.savefig(HERE / "day54_ann_tradeoff.png", dpi=110)
print("Saved day54_ann_tradeoff.png")

# ------------------------------------------------------------
# 3. Chroma on real bank questions
# ------------------------------------------------------------
print("\n=== 3. Chroma: a vector DB with metadata ===")
import chromadb  # noqa: E402

texts, intents = load("train")
tfidf = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)
svd = TruncatedSVD(128, random_state=53).fit(tfidf.fit_transform(texts))    # Day 53's local embedder
embed = lambda xs: normalise(svd.transform(tfidf.transform(xs)))

client = chromadb.PersistentClient(path=str(DATA / "chroma"))               # saved to disk
try:
    client.delete_collection("bank_questions")
except Exception:
    pass
col = client.create_collection("bank_questions", embedding_function=None,   # I bring my own vectors
                               metadata={"hnsw:space": "cosine"})           # Chroma uses HNSW inside
topic = lambda i: "card" if "card" in i else ("transfer" if "transfer" in i else "other")
vecs = embed(texts)
for s in range(0, len(texts), 5_000):
    col.add(ids=[str(i) for i in range(s, min(s + 5_000, len(texts)))],
            embeddings=vecs[s:s + 5_000].tolist(), documents=texts[s:s + 5_000],
            metadatas=[{"intent": intents[i], "topic": topic(intents[i])} for i in range(s, min(s + 5_000, len(texts)))])
print(f"Stored {col.count():,} questions with their intent as metadata")

q = "my payment to a friend hasn't arrived"
for where in (None, {"topic": "transfer"}):
    res = col.query(query_embeddings=embed([q]).tolist(), n_results=3, where=where)
    print(f"Query {q!r}" + (f" WHERE {where}" if where else ""))
    for doc, meta, dist in zip(res["documents"][0], res["metadatas"][0], res["distances"][0]):
        print(f"   sim {1 - dist:.2f}  {doc[:58]!r:62s} [{meta['intent']}]")

# ------------------------------------------------------------
# 4. pgvector
# ------------------------------------------------------------
print("""
=== 4. pgvector: vectors inside Postgres (concept; needs a Postgres server) ===
  CREATE EXTENSION vector;
  CREATE TABLE faq (id serial PRIMARY KEY, question text, answer text, bank text, embedding vector(128));
  CREATE INDEX ON faq USING hnsw (embedding vector_cosine_ops);
  SELECT question, 1 - (embedding <=> :query_vec) AS similarity
  FROM faq WHERE bank = 'demo' ORDER BY embedding <=> :query_vec LIMIT 3;   -- <=> = cosine distance

Which one when:
  FAISS     a library, in memory, fastest; I manage saving + metadata myself
  Chroma    a small database: vectors + text + metadata filters, on disk, easy to start
  pgvector  vectors next to my normal tables in Postgres: one database, SQL joins, backups""")
