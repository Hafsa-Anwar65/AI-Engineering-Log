"""
Day 55 · Chunking strategies (fixed, overlap, by heading) + hybrid search (BM25 + semantic)

The robot's knowledge = a document (docs/demo_bank_guide.md, a made-up bank I wrote).
Before searching it, it must be cut into pieces ("chunks"). Then:

1. Three ways to chunk: fixed size, fixed + overlap, by heading
2. BM25 keyword search, written by hand (and checked against rank_bm25)
3. Semantic search with Day 53's embeddings
4. Hybrid: both, merged with Reciprocal Rank Fusion
5. Score every chunker x retriever on 16 test questions

    python "Day 55 - Chunking and Hybrid Search.py"
"""
import csv
import math
import re
import urllib.request
from collections import Counter
from pathlib import Path

import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer

HERE = Path(__file__).parent
DOC = (HERE / "docs" / "demo_bank_guide.md").read_text(encoding="utf-8")

# Test questions in visitor words (not copied from the guide) + a phrase the right chunk must contain
QUESTIONS = [
    ("what papers do I need for a savings account", "original CNIC and one proof of income"),
    ("I'm a student, can I open an account without a salary slip", "Students can use a student card"),
    ("how much money to open a savings account", "Rs. 1,000"),
    ("my new card still hasn't come in the post", "within 7 working days"),
    ("someone stole my card what do I do", "block it at once"),
    ("how much is a new card if I lose mine", "Rs. 500 and arrives"),
    ("the machine ate my card", "within 3 days"),
    ("how much cash can I take out from the ATM in a day", "Rs. 50,000 for a classic card"),
    ("can I make my spending limit higher", "raising them needs a request"),
    ("how long does a cheque from another bank take", "1 to 2 working days"),
    ("I want to take out a lot of cash at the counter", "inform your branch one working day before"),
    ("money I sent to my friend at another bank never arrived", "after 24 hours"),
    ("is there a charge for sending money", "free up to Rs. 25,000"),
    ("are you open on saturday", "Saturday from 9:00 to 13:30"),
    ("I want to complain", "file a complaint in the app"),
    ("is there help for people in wheelchairs", "has a ramp"),
]


# ------------------------------------------------------------
# 1. Chunkers
# ------------------------------------------------------------
def fixed_chunks(text, size=300, overlap=0):
    """Cut every `size` characters, stepping back `overlap` characters each time."""
    text = re.sub(r"\s+", " ", text)
    step = size - overlap
    return [text[i:i + size] for i in range(0, len(text), step) if text[i:i + size].strip()]


def heading_chunks(text):
    """One chunk per ### section, with its parent ## heading in front (keeps the context)."""
    chunks, parent, current, lines = [], "", None, []

    def flush():
        if current and lines:
            chunks.append(f"{parent} > {current}: " + " ".join(lines))

    for line in text.splitlines():
        if line.startswith("## "):
            flush(); parent, current, lines = line[3:], None, []
        elif line.startswith("### "):
            flush(); current, lines = line[4:], []
        elif line.strip() and current:
            lines.append(line.strip())
    flush()
    return chunks


CHUNKERS = {
    "fixed 300": fixed_chunks(DOC, 300, 0),
    "fixed 300 + overlap 75": fixed_chunks(DOC, 300, 75),
    "by heading": heading_chunks(DOC),
}

print("=== 1. Chunking ===")
for name, chunks in CHUNKERS.items():
    lens = [len(c) for c in chunks]
    print(f"{name:24s} {len(chunks):2d} chunks, {min(lens)}-{max(lens)} characters")
print("\nA fixed-size chunk can cut a fact in half:")
for c in CHUNKERS["fixed 300"]:
    if "lost or stolen" in c.lower():
        print("  ...", c[-110:], "|<- cut")
        break
print("A heading chunk keeps a whole section with its title:")
print("  ", next(c for c in CHUNKERS["by heading"] if c.startswith("Cards > Lost"))[:150], "...")


# ------------------------------------------------------------
# 2. BM25 by hand
# ------------------------------------------------------------
STOP = set("a an the is are to of and or in on at for my i me do can how what it you your with be from by this that".split())


def tokenize(text):
    return [w for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in STOP]


class BM25:
    """Score = sum over query words of: idf(word) * tf * (k1+1) / (tf + k1 * (1 - b + b * len/avg_len))

    - idf: rare words count more ('swallowed' beats 'card')
    - tf saturates: saying a word 10 times isn't 10x better (k1)
    - long chunks are penalised a little (b)
    """

    def __init__(self, docs, k1=1.5, b=0.75):
        self.docs = [tokenize(d) for d in docs]
        self.k1, self.b = k1, b
        self.avg = sum(map(len, self.docs)) / len(self.docs)
        df = Counter(w for d in self.docs for w in set(d))
        n = len(self.docs)
        self.idf = {w: math.log((n - c + 0.5) / (c + 0.5) + 1) for w, c in df.items()}
        self.tf = [Counter(d) for d in self.docs]

    def scores(self, query):
        q = tokenize(query)
        out = np.zeros(len(self.docs))
        for i, (tf, d) in enumerate(zip(self.tf, self.docs)):
            for w in q:
                if w in tf:
                    f = tf[w]
                    out[i] += self.idf[w] * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * len(d) / self.avg))
        return out


heading = CHUNKERS["by heading"]
mine = BM25(heading).scores("card swallowed by the atm")
try:
    from rank_bm25 import BM25Okapi
    ref = BM25Okapi([tokenize(c) for c in heading]).get_scores(tokenize("card swallowed by the atm"))
    print("\n=== 2. BM25 ===\nSame top chunk as rank_bm25:", mine.argmax() == ref.argmax(),
          "->", heading[mine.argmax()][:50])
except ImportError:
    print("\n=== 2. BM25 ===\n(pip install rank_bm25 to compare) top chunk:", heading[mine.argmax()][:50])


# ------------------------------------------------------------
# 3. Semantic search (Day 53's embedder, trained on 10k bank questions)
# ------------------------------------------------------------
def banking77_texts():
    p = HERE / "data" / "banking77_train.csv"
    if not p.exists():
        p.parent.mkdir(exist_ok=True)
        urllib.request.urlretrieve("https://raw.githubusercontent.com/PolyAI-LDN/task-specific-datasets/"
                                   "master/banking_data/train.csv", p)
    return [r["text"] for r in csv.DictReader(open(p, encoding="utf-8"))]


corpus = banking77_texts() + [c for cs in CHUNKERS.values() for c in cs]
tfidf = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)
svd = TruncatedSVD(128, random_state=53).fit(tfidf.fit_transform(corpus))


def embed(texts):
    v = svd.transform(tfidf.transform(texts))
    return v / np.linalg.norm(v, axis=1, keepdims=True).clip(1e-9)


# ------------------------------------------------------------
# 4. Hybrid with Reciprocal Rank Fusion
# ------------------------------------------------------------
def rrf(*rankings, k=60):
    """Each list votes 1/(k + rank). Uses only the ORDER, so BM25 and cosine scores need no rescaling."""
    score = Counter()
    for ranking in rankings:
        for rank, idx in enumerate(ranking):
            score[idx] += 1 / (k + rank + 1)
    return [idx for idx, _ in score.most_common()]


class Retriever:
    def __init__(self, chunks):
        self.chunks = chunks
        self.bm25 = BM25(chunks)
        self.vecs = embed(chunks)

    def search(self, query, how):
        kw = list(np.argsort(-self.bm25.scores(query)))
        sem = list(np.argsort(-(self.vecs @ embed([query])[0])))
        return {"BM25": kw, "semantic": sem, "hybrid": rrf(kw, sem)}[how]


# ------------------------------------------------------------
# 5. Evaluate
# ------------------------------------------------------------
print("\n=== 3-5. Which chunker + retriever finds the answer? (16 questions) ===")


def evaluate(chunks, how):
    r = Retriever(chunks)
    hit1 = hit3 = mrr = 0.0
    misses = []
    for q, answer in QUESTIONS:
        ranked = r.search(q, how)
        pos = next((i for i, idx in enumerate(ranked) if answer.lower() in re.sub(r"\s+", " ", chunks[idx]).lower()), None)
        if pos is None or pos > 0:
            misses.append(q)
        if pos is not None:
            hit1 += pos == 0
            hit3 += pos < 3
            mrr += 1 / (pos + 1)
    n = len(QUESTIONS)
    return hit1 / n, hit3 / n, mrr / n, misses


print(f"{'chunker':24s} {'retriever':9s} | hit@1 | hit@3 |  MRR")
table, all_misses = {}, {}
for cname, chunks in CHUNKERS.items():
    for how in ("BM25", "semantic", "hybrid"):
        h1, h3, mrr, misses = evaluate(chunks, how)
        table[cname, how] = (h1, h3, mrr)
        all_misses[cname, how] = misses
        print(f"{cname:24s} {how:9s} | {h1:5.2f} | {h3:5.2f} | {mrr:5.2f}")

best = max(table, key=lambda k: (table[k][2], table[k][0]))
print(f"\nBest: {best[0]} + {best[1]}  (MRR {table[best][2]:.2f})")
print("Still missed at rank 1 by the best setup:", all_misses[best] or "none")
for how in ("BM25", "semantic"):
    only_hybrid = set(all_misses["by heading", how]) - set(all_misses["by heading", "hybrid"])
    if only_hybrid:
        print(f"Hybrid fixed what {how} alone missed: {sorted(only_hybrid)}")

r = Retriever(heading)
q = "the machine ate my card"
print(f"\nExample: {q!r}")
for how in ("BM25", "semantic", "hybrid"):
    print(f"  {how:9s} top: {heading[r.search(q, how)[0]][:60]}")
