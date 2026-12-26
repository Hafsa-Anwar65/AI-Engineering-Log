"""Hybrid index: BM25 keywords + embeddings, merged with Reciprocal Rank Fusion."""
import math
import os
import re
from collections import Counter
from pathlib import Path

import joblib
import numpy as np

from faq_search.loader import Chunk

STOP = set("a an the is are to of and or in on at for my i me do can how what it you your with be from by "
           "this that if there was i'm im".split())


def tokenize(text: str) -> list[str]:
    return [w for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in STOP]


class BM25:
    def __init__(self, texts, k1=1.5, b=0.75):
        docs = [tokenize(t) for t in texts]
        self.k1, self.b = k1, b
        self.lens = np.array([len(d) for d in docs], dtype=float)
        self.avg = self.lens.mean()
        self.tf = [Counter(d) for d in docs]
        df = Counter(w for d in docs for w in set(d))
        self.idf = {w: math.log((len(docs) - c + 0.5) / (c + 0.5) + 1) for w, c in df.items()}

    def scores(self, query: str) -> np.ndarray:
        q = tokenize(query)
        out = np.zeros(len(self.tf))
        for i, tf in enumerate(self.tf):
            norm = self.k1 * (1 - self.b + self.b * self.lens[i] / self.avg)
            out[i] = sum(self.idf[w] * tf[w] * (self.k1 + 1) / (tf[w] + norm) for w in q if w in tf)
        return out


class Embedder:
    """OpenAI embeddings if OPENAI_API_KEY is set, else a local TF-IDF + SVD model (Day 53)."""

    def __init__(self, fit_texts, dim=128):
        self.kind = "local"
        if os.environ.get("OPENAI_API_KEY"):
            try:
                from openai import OpenAI
                self.client, self.kind = OpenAI(), "openai"
                return
            except ImportError:
                pass
        from sklearn.decomposition import TruncatedSVD
        from sklearn.feature_extraction.text import TfidfVectorizer
        self.tfidf = TfidfVectorizer(ngram_range=(1, 2), min_df=1, sublinear_tf=True)
        m = self.tfidf.fit_transform(fit_texts)
        self.svd = TruncatedSVD(min(dim, m.shape[1] - 1), random_state=56).fit(m)

    def __call__(self, texts) -> np.ndarray:
        if self.kind == "openai":
            r = self.client.embeddings.create(model="text-embedding-3-small", input=list(texts))
            v = np.array([d.embedding for d in r.data], dtype=np.float32)
        else:
            v = self.svd.transform(self.tfidf.transform(texts))
        return v / np.linalg.norm(v, axis=1, keepdims=True).clip(1e-9)


def rrf(*rankings, k=60):
    score = Counter()
    for ranking in rankings:
        for rank, idx in enumerate(ranking):
            score[idx] += 1 / (k + rank + 1)
    return score.most_common()


class FAQIndex:
    def __init__(self, chunks: list[Chunk], extra_fit_texts=()):
        self.chunks = chunks
        texts = [c.text for c in chunks]
        self.bm25 = BM25(texts)
        self.embed = Embedder(list(extra_fit_texts) + texts)
        self.vecs = self.embed(texts)

    def search(self, query: str, k: int = 3, min_similarity: float = 0.15):
        """Hybrid top-k. Each hit says how sure we are; 'answerable' is False when
        neither keywords nor meaning found anything close (the robot should say so)."""
        kw = self.bm25.scores(query)
        sem = self.vecs @ self.embed([query])[0]
        fused = rrf(list(np.argsort(-kw)), list(np.argsort(-sem)))[:k]
        hits = [{"rank": r + 1, "source": self.chunks[i].source, "section": self.chunks[i].section,
                 "text": self.chunks[i].text, "keyword_score": round(float(kw[i]), 2),
                 "similarity": round(float(sem[i]), 3)} for r, (i, _) in enumerate(fused)]
        answerable = bool(hits) and (hits[0]["similarity"] >= min_similarity and hits[0]["keyword_score"] > 0)
        return {"query": query, "answerable": answerable, "hits": hits}

    def save(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path)

    @staticmethod
    def load(path: Path) -> "FAQIndex":
        return joblib.load(path)
