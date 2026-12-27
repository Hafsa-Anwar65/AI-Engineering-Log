# 📝 Week 8 · Transformers, Embeddings & Vector Search

> My notes, in my own words. One section per day. Plain Python first: no LangChain until Week 9.

**Days this week:**
[Day 51](#-day-51--tokens-bpe-temperature-hallucination) ·
[Day 52](#-day-52--attention--the-transformer) ·
[Day 53](#-day-53--embeddings--cosine-similarity) ·
[Day 54](#-day-54--vector-databases-faiss-chroma-pgvector-hnsw) ·
[Day 55](#-day-55--chunking--hybrid-search) ·
[Day 56](#-day-56--build-bank-faq-semantic-search) ·
[Day 57](#-day-57--week-8-review--50-question-test-set)

**Goal of the week:** search bank questions by **meaning**, not by keyword, so the robot understands "my card got eaten by the machine" without that exact sentence in its rules.

---

## 📅 Day 51 · Tokens, BPE, Temperature, Hallucination

**Date:** Dec 21, 2026
**Code:** [`Day 51 - Tokens BPE Sampling and Hallucination.py`](./Day%2051%20-%20Tokens%20BPE%20Sampling%20and%20Hallucination.py)

### 1. Tokens (BPE)

LLMs don't read letters or words, they read **tokens**. BPE builds them: start with single letters, then keep gluing the most common neighbouring pair.

My BPE, trained on 10 bank sentences:

```text
first merges: e_ | t_ | th | ou | r_ | the_ | ca | ._
'You can deposit a cheque at the counter.' -> 9 tokens: you_ | can_ | deposit_ | a_ | cheque_ | at_ | the_ | counter_ | ._
'Cryptocurrency'                           -> 13 tokens: c | r | y | p | t | o | c | u | r | r | en | c | y_
```

| Merges learned | Corpus size in tokens |
|:-:|:-:|
| 0 (letters) | 673 |
| 30 | 432 |
| 120 | 226 |
| 300 | 140 |

- Words the tokenizer saw a lot = 1 token. New words = many small pieces
- **Roman Urdu and Urdu script usually take more tokens** than English, because the tokenizer saw less of them: more cost for the same message

### 2. Context Window & Cost

| | |
|---|---|
| 1 token | ~4 characters ~ 0.75 English words |
| Context window | Max tokens per call, **input + output together** (128k ≈ 96,000 words) |
| Cost | Price per million input tokens + price per million output tokens |

With example prices ($0.15 in / $0.60 out per 1M): a question + 1,500 tokens of FAQ + a 120-token answer = **$0.0003**; 500 questions a day for a month = **~$4.50**. Sending fewer, better FAQ chunks = cheaper **and** faster.

### 3. Temperature & Top-p

Next word after *"Your ATM card is ..."* (pretend model scores):

| | blocked | active | expired | ready | delivered | pizza |
|---|:-:|:-:|:-:|:-:|:-:|:-:|
| temperature 0.2 | **0.98** | 0.02 | 0 | 0 | 0 | 0 |
| temperature 1.0 | 0.53 | 0.24 | 0.11 | 0.07 | 0.05 | 0.00 |
| temperature 2.0 | 0.35 | 0.23 | 0.16 | 0.13 | 0.10 | **0.03** |

- **Temperature** = how adventurous: low = always the top word, high = even "pizza" gets a chance
- **Top-p 0.9** = only pick from the smallest group of words that covers 90% (here: blocked, active, expired, ready) and cut the silly tail
- For a bank robot: **low temperature**. Same question → same safe answer

### 4. Why Models Hallucinate

A tiny model that only knows "which word follows which" produced:

```text
'you can deposit cash from any atm limit for card'   <- built from real pieces, but FALSE
```

My corpus says you **withdraw** cash from any ATM and **deposit** at a deposit machine. The model glued true pieces into a false claim, with full confidence. Big LLMs do the same thing in a smarter way: they predict **likely** text, not **checked** facts.

**Fixes:** give the facts in the prompt (RAG, Week 10), low temperature, let it say "I don't know", and test answers against a question set.

---

## 📅 Day 52 · Attention & the Transformer

**Date:** Dec 22, 2026
**Code:** [`Day 52 - Attention and the Transformer.py`](./Day%2052%20-%20Attention%20and%20the%20Transformer.py)

### 1. Q, K, V

Every word makes three vectors from three learned matrices:

| | Question it answers | Everyday version |
|---|---|---|
| **Query** | What am I looking for? | What I type in a search box |
| **Key** | What do I offer? | A book's title on the shelf |
| **Value** | What do I pass on? | The book's content |

```python
scores  = Q @ K.T / np.sqrt(d)   # how well each word's question matches each word's title
weights = softmax(scores)        # each row adds up to 1
out     = weights @ V            # each word becomes a mix of the words it paid attention to
```

My NumPy version = `torch.nn.functional.scaled_dot_product_attention` ✅

### 2. Why Divide by √d

| d | Spread of dot products | Top softmax weight, unscaled | Scaled |
|:-:|:-:|:-:|:-:|
| 4 | 2.0 | 0.63 | 0.33 |
| 64 | 7.9 | 0.94 | 0.30 |
| 512 | 22.7 | **1.00** | 0.32 |

Without scaling, big vectors make softmax stare at **one** word and learning stalls.

### 3. Causal Mask

A chat model writes left to right, so a word must not see the **future**: scores above the diagonal become −∞ → weight 0. "withdraw" (first word) sees only itself `[1, 0, 0, 0, 0]`. Also matches PyTorch's `is_causal=True` ✅

![Attention](./day52_attention.png)

(Random matrices, before training: the weights are nearly even. Training is what makes "atm" learn to look at "cash".)

### 4. One Transformer Block

```text
token ids (1, 7) -> embeddings + positions (1, 7, 64) -> block -> (1, 7, 64)
block = LayerNorm -> multi-head attention (4 heads) -> + residual
      -> LayerNorm -> feed-forward (64 -> 256 -> 64) -> + residual       = 49,984 weights
```

- **Multi-head:** 4 attentions side by side, each can watch a different thing (grammar, meaning, position)
- **Positions** are added because attention alone has no idea of word order
- **Residual** (`x + ...`): add, don't replace, so deep stacks still train
- GPT-style models = dozens of these blocks, with thousands of numbers per token

---

## 📅 Day 53 · Embeddings & Cosine Similarity

**Date:** Dec 23, 2026
**Code:** [`Day 53 - Embeddings and Cosine Similarity.py`](./Day%2053%20-%20Embeddings%20and%20Cosine%20Similarity.py)

### 1. What an Embedding Is

Text → a list of numbers, where **similar meaning → nearby numbers**. Like coordinates on a map of meaning.

My script uses the **OpenAI embeddings SDK** when `OPENAI_API_KEY` is set. Without a key, it trains a small model on the spot: TF-IDF + SVD on Banking77's 10,003 questions → **128 numbers** per question. All the numbers below are from the local model.

### 2. Cosine Similarity (by hand)

```python
cos = a @ b / (np.linalg.norm(a) * np.linalg.norm(b))   # 1 = same direction, 0 = unrelated
```

| Pair | Cosine |
|---|:-:|
| "I lost my card" vs "Someone stole my card" | +0.57 |
| "I lost my card" vs "My card is missing" | +0.48 |
| "How do I top up my account?" vs "I want to add money to my account" | +0.16 |
| "Why was I charged a fee?" vs "There is an extra charge on my statement" | **−0.01** ❌ |
| "I lost my card" vs "What is the exchange rate?" | +0.01 |

Always **normalise**: raw dot product picked the same neighbour as cosine for only **27%** of queries (long vectors win dot products).

### 3. Search by Meaning

```text
'can I get money back for something I bought'
   0.77  'How can i get a refund for something i just bought?'   [request_refund] ✅
'my card got swallowed by the machine'
   0.84  'i havent got my card'                                   [card_arrival]   ❌ (should be card_swallowed)
'mera card kho gaya hai'
   0.90  "I couldn't complete card activation."                   [activate_my_card] ❌
```

Nearest train question has the right intent for **70.2%** of 3,080 test questions (top-5: **87.9%**). Random guessing: 1.3%.

![Embeddings](./day53_embeddings.png)

### 4. What My Small Model Can't Do

| Weakness | Why |
|---|---|
| "charged a fee" ≠ "extra charge" | It only knows words that appear **together**, not true meaning |
| Roman Urdu fails | It never saw a Roman Urdu word |
| "swallowed" missed | Too few examples of that word |

A big pretrained model (the SDK path) learned from billions of sentences in many languages: exactly these cases are what it fixes. The search code stays the **same**, only `embed()` changes.

---

## 📅 Day 54 · Vector Databases: FAISS, Chroma, pgvector, HNSW

**Date:** Dec 24, 2026
**Code:** [`Day 54 - Vector Databases FAISS Chroma HNSW.py`](./Day%2054%20-%20Vector%20Databases%20FAISS%20Chroma%20HNSW.py)

### 1. The Problem

Comparing a question with **every** stored vector is exact but slow, and it gets slower with every vector added. A vector index finds **almost** the best matches much faster.

### 2. FAISS on 200,000 Vectors (1 CPU core)

| Index | ms per query | recall@10 |
|---|:-:|:-:|
| Flat (exact, checks all) | 8.2 | 1.000 |
| **HNSW** efSearch=16 | 0.059 | 0.954 |
| **HNSW** efSearch=32 | **0.092** | **0.990** |
| HNSW efSearch=128 | 0.362 | 1.000 |
| IVF nprobe=1 | 0.022 | 0.780 |
| IVF nprobe=64 | 0.505 | 0.933 |

HNSW at efSearch=32: **~90x faster** than exact, and 99% of the true top-10 found.

![ANN tradeoff](./day54_ann_tradeoff.png)

### 3. HNSW in One Picture

A **multi-floor map of shortcuts**:
- Top floor: few points, long links (motorways between cities)
- Lower floors: more points, shorter links; the bottom floor has every point
- Search: start at the top, hop towards the query, go down a floor, repeat
- **efSearch** = how many candidates it keeps while hopping: bigger = better recall, slower

**IVF** = put vectors into 1,024 buckets, search only the `nprobe` closest buckets. Building it took 3 s vs 57 s for HNSW, but on overlapping data it needs many buckets to get good recall.

### 4. Chroma: Vectors + Text + Metadata

```python
col = client.create_collection("bank_questions", embedding_function=None,   # I bring my own vectors
                               metadata={"hnsw:space": "cosine"})
col.query(query_embeddings=..., n_results=3, where={"topic": "transfer"})
```

```text
"my payment to a friend hasn't arrived"
   no filter:                 'Why hasn't my payment shown up yet?'                    [pending_card_payment]
   WHERE topic = 'transfer':  'Why hasn't my transaction arrived to my friend yet?'   [transfer_not_received_by_recipient] ✅
```

**Metadata filters** fixed a wrong match: useful later for "only this bank's documents" or "only Urdu answers".

### 5. Which One When

| | What it is | Use when |
|---|---|---|
| **FAISS** | A library, in memory | Fastest; I handle saving + metadata myself |
| **Chroma** | A small database on disk | Text + metadata filters, easy start (EscortBot v1) |
| **pgvector** | Vectors inside Postgres | Vectors next to my normal tables: one database, SQL joins, backups |

```sql
CREATE TABLE faq (id serial PRIMARY KEY, question text, answer text, embedding vector(128));
CREATE INDEX ON faq USING hnsw (embedding vector_cosine_ops);
SELECT question FROM faq ORDER BY embedding <=> :query_vec LIMIT 3;   -- <=> = cosine distance
```

---

## 📅 Day 55 · Chunking + Hybrid Search

**Date:** Dec 25, 2026
**Code:** [`Day 55 - Chunking and Hybrid Search.py`](./Day%2055%20-%20Chunking%20and%20Hybrid%20Search.py) · **Document:** [`docs/demo_bank_guide.md`](./docs/demo_bank_guide.md) (a made-up "Demo Bank" guide I wrote, 668 words, 15 sections)

### 1. Why Chunk?

The robot can't send a whole bank manual with every question (cost, Day 51), and one big vector for a whole document is too blurry to search. So: cut it into pieces, embed each piece, search the pieces.

| Chunker | How | Chunks |
|---|---|:-:|
| Fixed 300 | Every 300 characters | 13 |
| Fixed 300 + overlap 75 | Same, but each piece repeats the last 75 characters | 17 |
| **By heading** | One piece per `###` section, with its `##` parent in front | 15 |

Fixed size cuts facts in half:

```text
... call the helpline so we can block it and send a new one. ### Lost or stolen ca |<- cut
```

A heading chunk keeps the whole section **and its title**: `Cards > Lost or stolen card: If your card is lost or stolen, block it at once ...`

### 2. BM25 (Keyword Search, by Hand)

For each query word: **rare words count more** (idf), repeating a word helps less and less (k1), long chunks are penalised a little (b). Same top chunk as the `rank_bm25` library ✅

### 3. Hybrid = BM25 + Semantic, Merged by Rank

```python
def rrf(*rankings, k=60):                 # Reciprocal Rank Fusion
    for ranking in rankings:
        for rank, idx in enumerate(ranking):
            score[idx] += 1 / (k + rank + 1)
```

RRF only uses the **order**, so BM25 scores (0–20) and cosine scores (−1 to 1) never need to be rescaled.

### 4. Results on 16 Questions in Visitor Words

| Chunker | Retriever | hit@1 | hit@3 | MRR |
|---|---|:-:|:-:|:-:|
| Fixed 300 | BM25 | 0.38 | 0.69 | 0.56 |
| Fixed 300 | Semantic | 0.31 | 0.69 | 0.53 |
| Fixed 300 + overlap | Hybrid | 0.31 | 0.69 | 0.52 |
| By heading | BM25 | 0.56 | **0.88** | 0.70 |
| By heading | Semantic | 0.44 | 0.81 | 0.64 |
| **By heading** | **Hybrid** | **0.69** | 0.81 | **0.76** |

(hit@1 = right chunk first; MRR = 1 if first, 0.5 if second, 0.33 if third ... averaged)

**What each one fixed:**

| Question | BM25 alone | Semantic alone | Hybrid |
|---|---|---|---|
| "the machine ate my card" | ❌ "Lost or stolen card" (matched *card*) | ✅ "Card swallowed by an ATM" | ✅ |
| "what papers do I need for a savings account" | ✅ (exact words *savings account*) | ❌ | ✅ |

### 5. Lessons

- **Chunking mattered more than the search method**: heading chunks beat fixed chunks with every retriever
- **Overlap didn't help here**: the guide is short and well structured, so repeated text only made pieces look more alike. It helps more with long text that has no headings
- **Keywords and meaning fail on different questions**, so combining them wins
- Still missed at rank 1: 5 questions, e.g. "is there help for people in wheelchairs" (the guide says *ramp* and *disabilities*). A pretrained embedding model (Day 53's SDK path) should fix these, and Week 10 adds a **reranker**

---

## 📅 Day 56 · 🛠️ Build: Bank FAQ Semantic Search

**Date:** Dec 26, 2026
**Code:** [`Day 56 - Bank FAQ Semantic Search/`](./Day%2056%20-%20Bank%20FAQ%20Semantic%20Search/)

### 1. What I Built

Days 51–55 joined into one small search engine, in plain Python:

```text
documents -> chunks (by heading) -> BM25 + embeddings -> RRF -> top 3 chunks + source + section
                                                                 -> "answerable?" else call staff
```

| Piece | From |
|---|---|
| Heading chunks with parent title; paragraph chunks + overlap for PDFs | Day 55 |
| BM25 by hand | Day 55 |
| Embedder: OpenAI SDK if there's a key, else local TF-IDF + SVD | Day 53 |
| Reciprocal Rank Fusion | Day 55 |
| FastAPI `/search` endpoint | Week 7 |

### 2. Knowledge (and Copyright)

- `demo_bank_guide.md`: my made-up Demo Bank
- `consumer_rights_notes.md`: **my own short notes** from public SBP and Banking Mohtasib pages (complain to the bank's CMU first; after 45 days or if unhappy, go to the Banking Mohtasib; SBP's consumer protection helpline), with links
- `fetch_sources.py` downloads the official SBP PDFs/pages into `data/sources/`, which is **git-ignored**: the repo keeps links and my notes, never copies of their documents

### 3. Results

| hit@1 | hit@3 | MRR | Off-topic refused | Real questions wrongly refused |
|:-:|:-:|:-:|:-:|:-:|
| 0.538 | **0.846** | 0.686 | **5/6** | 1/26 |

### 4. What It Got Wrong

| Question | What happened | Why |
|---|---|---|
| "what is the weather in Karachi today" | Not refused | *Karachi* matched the SBP address. A keyword hit alone shouldn't mean "answerable" |
| "is there a charge for sending money" | Found *Transfers*, missed *Transfer fees* | Both sections share words |
| "I live in Dubai and have a problem with my bank" | Missed *Pakistanis living abroad* | My small embedder doesn't know Dubai = abroad |

> 💡 The most useful file I wrote today is `questions.json`: 32 questions with the phrase the right chunk must contain. Every change from now on (pretrained embeddings, a reranker, an LLM) gets measured on it, and a test fails if hit@3 drops below 0.8.

### 5. Next

Week 9: **LangChain from the basics**: an LLM writes the answer from these top 3 chunks, with the source shown to the visitor.

---

## 📅 Day 57 · 🔁 Week 8 Review + 50-Question Test Set

**Date:** Dec 27, 2026
**Code:** [`Day 57 - Week 8 Review and Test Set.py`](./Day%2057%20-%20Week%208%20Review%20and%20Test%20Set.py) · [`test_set_50.json`](./Day%2056%20-%20Bank%20FAQ%20Semantic%20Search/test_set_50.json) · [`baseline_week8.json`](./Day%2056%20-%20Bank%20FAQ%20Semantic%20Search/baseline_week8.json)

### 1. From Memory: 6/6 ✅

Temperature, attention rows summing to 1, cosine ignoring length, BM25 rare words, RRF, HNSW's speed/recall trade.

### 2. More Documents

| Document | Chunks |
|---|:-:|
| `demo_bank_guide.md` (accounts, cards, cash, transfers, branch) | 15 |
| `consumer_rights_notes.md` (my notes from SBP + Banking Mohtasib pages) | 10 |
| **new** `demo_bank_digital_banking.md` (app sign-up, PIN, bills, top-up, security) | 9 |
| **Total** | **34** |

Plus one more official source in `sources.yaml`: SBP's consumer education page (payment cards, ATM guidelines, banking glossary), downloaded on my laptop, never committed.

### 3. The 50-Question Test Set

- **30 English + 20 Roman Urdu**, the way visitors really talk: *"ATM machine ne mera card rakh liya"*, *"bank ne meri shikayat ka jawab nahi diya"*
- 8 topics: accounts, cards, cash, transfers, branch, complaints, safety, digital
- Every answer phrase checked to appear in **exactly one** chunk (I found and fixed "Rs. 1,000", which appeared twice)

### 4. Baseline (Week 8 engine: BM25 + local LSA)

| | n | hit@1 | hit@3 | MRR | Wrongly refused |
|---|:-:|:-:|:-:|:-:|:-:|
| **All** | 50 | 0.60 | **0.82** | 0.69 | 6 |
| English | 30 | 0.63 | 0.83 | 0.72 | 2 |
| Roman Urdu | 20 | 0.55 | 0.80 | 0.65 | 4 |

| Topic | hit@3 |
|---|:-:|
| branch, cash, digital, safety | 1.00 |
| cards | 0.82 |
| accounts | 0.78 |
| transfers | 0.50 |
| complaints | **0.40** |

### 5. What I Learned

- **Roman Urdu did better than I expected (0.80)**, but only because visitors mix in English words: *card, ATM, cheque, PIN, account*. The 4 misses have none: *"naya card kab tak aayega"* worked only partly, *"maine paise bheje lekin pohanche nahi"* failed completely
- **Complaints and transfers are weakest**: their questions use words like *ignored, missing, never arrived* that aren't in the documents
- The Day 56 questions still score hit@3 **0.846**, and adding the third document fixed the one wrongly refused question (now 0/26)

> 💡 `baseline_week8.json` is now the score to beat. Week 9 adds an LLM, Week 10 adds proper RAG (pretrained embeddings, reranking): each must show its number on the same 50 questions.

### 🛠️ What I Built This Week

| Day | Built |
|---|---|
| 51 | BPE tokenizer from scratch, cost maths, temperature/top-p, a hallucinating bigram model |
| 52 | Attention + causal mask in NumPy (= PyTorch), one transformer block |
| 53 | Embeddings + cosine by hand; semantic search over 10k bank questions (70% right intent) |
| 54 | FAISS HNSW vs IVF vs exact on 200k vectors; Chroma with metadata filters |
| 55 | 3 chunkers × 3 retrievers; heading chunks + hybrid search won |
| 56 | 🛠️ Bank FAQ search engine: hybrid, "answerable" check, FastAPI, 8 tests |
| 57 | 50-question English + Roman Urdu test set and the Week 8 baseline |

---

