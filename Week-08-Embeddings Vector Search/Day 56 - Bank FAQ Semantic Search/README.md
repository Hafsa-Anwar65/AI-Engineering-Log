# 🔎 Bank FAQ Semantic Search · Week 8 Project

Search bank help documents by **meaning**, so EscortBot can answer "the machine ate my card" even though the guide says "Card swallowed by an ATM". Plain Python: no LangChain, no vector-DB server. Part of my [AI Engineering Log](../../README.md).

```text
knowledge/*.md + data/sources/*.pdf|html
   -> chunks (by heading; paragraphs + overlap for PDFs/pages)
   -> BM25 keywords  +  embeddings (cosine)
   -> Reciprocal Rank Fusion -> top 3 chunks with source + section
   -> "answerable?"  (if nothing is close, the robot calls staff instead of guessing)
```

## 📊 Results (`python search.py eval`)

26 questions in visitor words + 6 off-topic ones, over 25 chunks from 2 documents:

| Metric | Score |
|---|:-:|
| Right chunk first (hit@1) | 0.538 |
| Right chunk in top 3 (hit@3) | **0.846** |
| MRR | 0.686 |
| Off-topic questions refused | **5 / 6** |
| Real questions wrongly refused | 1 / 26 |

```text
$ python search.py "the machine ate my card"
[1] demo_bank_guide.md · Cards > Card swallowed by an ATM  (sim 0.413, bm25 2.08)

$ python search.py "where do I complain first about my bank"
[1] consumer_rights_notes.md · Complaints > Where to complain first
```

**Honest misses:**
- "what is the weather in Karachi today" was **not** refused: *Karachi* matched the SBP address in my notes. A keyword match alone shouldn't count as "answerable"
- "is there a charge for sending money" found the *Transfers* section but not *Transfer fees*
- "I live in Dubai..." didn't match *Pakistanis living abroad*: the local embedder doesn't know Dubai is abroad

**Day 57 update:** added `knowledge/demo_bank_digital_banking.md` (app, bills, security; now 34 chunks) and a **50-question test set** (30 English + 20 Roman Urdu) in `test_set_50.json`. Baseline in `baseline_week8.json`: hit@3 **0.82** overall (English 0.83, Roman Urdu 0.80). On `questions.json` hit@3 stays 0.846, and no real question is wrongly refused now (0/26).

These are exactly what a pretrained embedding model (`OPENAI_API_KEY`) and a **reranker** (Week 10) should fix, and `questions.json` will tell me if they do.

## 📚 Knowledge

| File | What | In git? |
|---|---|:-:|
| `knowledge/demo_bank_guide.md` | A made-up "Demo Bank" guide I wrote (Day 55) | ✅ |
| `knowledge/demo_bank_digital_banking.md` | Made-up Demo Bank app, bills and security guide (Day 57) | ✅ |
| `knowledge/consumer_rights_notes.md` | My own short notes from public SBP + Banking Mohtasib pages, with links | ✅ |
| `data/sources/` | Official SBP PDFs and pages from `sources.yaml`, downloaded by `fetch_sources.py` | ❌ git-ignored |

The official documents stay on SBP's site: the repo has the links and my own notes, never copies.

## ▶️ Run it

```bash
pip install -r requirements.txt
python fetch_sources.py          # optional: download the SBP documents in sources.yaml
python search.py build           # chunk + index everything -> data/faq_index.joblib
python search.py "someone stole my card"
python search.py eval
uvicorn faq_search.api:app       # GET /search?q=...&k=3, GET /health
python -m pytest -v tests        # 8 tests
```

## 📁 Files

| File | What it is |
|---|---|
| `faq_search/loader.py` | Read .md/.txt/.html/.pdf, heading chunks + paragraph chunks with overlap |
| `faq_search/index.py` | BM25 by hand, embedder (SDK or local), RRF, "answerable" check, save/load |
| `faq_search/build.py` | Build the index from `knowledge/` + `data/sources/` |
| `faq_search/api.py` | FastAPI `/search` for the Brain API |
| `search.py` | CLI: build, ask, eval |
| `questions.json` | 32 test questions with the phrase the right chunk must contain |
| `test_set_50.json` · `baseline_week8.json` | Day 57: 50 questions (English + Roman Urdu) and today's scores on them |
| `tests/` | 8 tests incl. a quality floor (hit@3 ≥ 0.8) |

> ⚠️ Demo Bank is not a real bank. Rules in my notes can change: always check the official SBP pages.
