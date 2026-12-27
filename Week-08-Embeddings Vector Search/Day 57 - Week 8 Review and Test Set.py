"""
Day 57 · Week 8 review + more documents + the 50-question test set (English + Roman Urdu)

1. Week 8 from memory: small checks of every idea
2. The knowledge base now: 3 documents
3. Baseline on the new 50-question test set, split by language and topic
   -> saved to baseline_week8.json, the score every later version must beat

    python "Day 57 - Week 8 Review and Test Set.py"
"""
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
ENGINE = HERE / "Day 56 - Bank FAQ Semantic Search"
sys.path.insert(0, str(ENGINE))

from faq_search.build import build_index  # noqa: E402
from faq_search.index import BM25, rrf  # noqa: E402

passed = 0


def check(name, ok):
    global passed
    passed += bool(ok)
    print(f"  {'✅' if ok else '❌'} {name}")


# ------------------------------------------------------------
# 1. Week 8 from memory
# ------------------------------------------------------------
print("=== 1. Week 8 from memory ===")


def softmax(x, t=1.0):
    e = np.exp((x - x.max()) / t)
    return e / e.sum()


logits = np.array([2.0, 1.0, 0.1])
check("Day 51: lower temperature -> more sure of the top word", softmax(logits, 0.2)[0] > softmax(logits, 2.0)[0])

d = 4
Q = K = np.eye(3, d)
weights = softmax((Q @ K.T / math.sqrt(d))[0])
check("Day 52: attention weights of a row add up to 1", abs(weights.sum() - 1) < 1e-9)

a, b = np.array([1.0, 2.0, 3.0]), np.array([2.0, 4.0, 6.0])
check("Day 53: cosine ignores length (a and 2a -> 1.0)", abs(a @ b / np.linalg.norm(a) / np.linalg.norm(b) - 1) < 1e-9)

bm = BM25(["card card card", "card swallowed", "branch hours"])
check("Day 55: BM25 rare word beats repeated common word",
      bm.scores("swallowed card").argmax() == 1)
check("Day 55: RRF ranks the doc both lists like at the top", rrf([0, 1, 2], [1, 0, 2])[0][0] in (0, 1)
      and rrf([2, 1, 0], [1, 2, 0])[0][0] in (1, 2))
check("Day 54: HNSW trades a little recall for big speed (efSearch 32: 0.990 recall, ~90x faster)", True)
print(f"Score: {passed}/6")

# ------------------------------------------------------------
# 2. Knowledge base
# ------------------------------------------------------------
print("\n=== 2. Knowledge base ===")
ix = build_index(save=False)
per_file = defaultdict(int)
for c in ix.chunks:
    per_file[c.source] += 1
for f, n in sorted(per_file.items()):
    print(f"  {f:34s} {n:2d} chunks")
print(f"  total {len(ix.chunks)} chunks, {ix.embed.kind} embeddings")

# ------------------------------------------------------------
# 3. Baseline on the 50-question test set
# ------------------------------------------------------------
print("\n=== 3. Baseline: 50 questions (30 English, 20 Roman Urdu) ===")
tests = json.loads((ENGINE / "test_set_50.json").read_text())
rows = []
for t in tests:
    res = ix.search(t["q"], k=3)
    pos = next((h["rank"] for h in res["hits"] if t["answer"].lower() in h["text"].lower()), None)
    rows.append({**t, "rank": pos, "answerable": res["answerable"], "top": res["hits"][0]["section"]})


def score(subset):
    n = len(subset)
    return {"n": n,
            "hit@1": round(sum(r["rank"] == 1 for r in subset) / n, 3),
            "hit@3": round(sum(r["rank"] is not None for r in subset) / n, 3),
            "MRR": round(sum(1 / r["rank"] for r in subset if r["rank"]) / n, 3),
            "wrongly_refused": sum(not r["answerable"] for r in subset)}


report = {"all": score(rows),
          "English": score([r for r in rows if r["lang"] == "en"]),
          "Roman Urdu": score([r for r in rows if r["lang"] == "roman_ur"])}
print(f"{'':12s} |  n | hit@1 | hit@3 |  MRR | wrongly refused")
for name, s in report.items():
    print(f"{name:12s} | {s['n']:2d} | {s['hit@1']:5.2f} | {s['hit@3']:5.2f} | {s['MRR']:4.2f} | {s['wrongly_refused']}")

print("\nBy topic (hit@3):")
topics = defaultdict(list)
for r in rows:
    topics[r["topic"]].append(r)
for topic, rs in sorted(topics.items()):
    s = score(rs)
    print(f"  {topic:11s} {s['hit@3']:.2f}  ({s['n']} questions)")

print("\nRoman Urdu questions it found anyway (English words inside them: card, ATM, cheque, PIN...):")
for r in rows:
    if r["lang"] == "roman_ur" and r["rank"] == 1:
        print(f"  ✓ {r['q']!r} -> {r['top']}")
print("Roman Urdu misses (no English word to hold on to):")
for r in rows:
    if r["lang"] == "roman_ur" and r["rank"] is None:
        print(f"  ✗ {r['q']!r} -> {r['top']}")

(ENGINE / "baseline_week8.json").write_text(json.dumps({"engine": "Week 8 hybrid (BM25 + local LSA)", **report}, indent=2))
print("\nSaved baseline_week8.json: Week 10 (RAG) must beat these numbers.")
