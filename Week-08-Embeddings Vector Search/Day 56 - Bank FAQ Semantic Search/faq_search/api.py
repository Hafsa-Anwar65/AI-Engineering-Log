"""FastAPI endpoint, so the Brain API (Week 7) or anyone else can search.

    uvicorn faq_search.api:app --reload      ->  GET /search?q=my card was stolen
"""
from pathlib import Path
from typing import Annotated

from fastapi import FastAPI, Query

from faq_search.index import FAQIndex
from faq_search.build import INDEX_FILE, build_index

app = FastAPI(title="Bank FAQ search", version="0.1.0")
_index: FAQIndex | None = None


def index() -> FAQIndex:
    global _index
    if _index is None:
        _index = FAQIndex.load(INDEX_FILE) if Path(INDEX_FILE).exists() else build_index()
    return _index


@app.get("/search")
def search(q: Annotated[str, Query(min_length=2, max_length=300)], k: Annotated[int, Query(ge=1, le=10)] = 3):
    return index().search(q, k)


@app.get("/health")
def health():
    ix = index()
    return {"status": "ok", "chunks": len(ix.chunks), "embeddings": ix.embed.kind,
            "sources": sorted({c.source for c in ix.chunks})}
