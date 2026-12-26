"""Command line for the FAQ search.

    python search.py build                         # read knowledge/ (+ data/sources/), save the index
    python search.py "someone stole my card"       # ask
    python search.py eval                          # score it on questions.json
"""
import json
import sys
from pathlib import Path

from faq_search.build import INDEX_FILE, build_index
from faq_search.index import FAQIndex

ROOT = Path(__file__).parent


def evaluate(ix: FAQIndex, verbose=True):
    qs = json.loads((ROOT / "questions.json").read_text())
    hit1 = hit3 = mrr = 0
    in_scope = [q for q in qs if q["answer"]]
    out_scope = [q for q in qs if not q["answer"]]
    for q in in_scope:
        res = ix.search(q["q"], k=3)
        pos = next((h["rank"] for h in res["hits"] if q["answer"].lower() in h["text"].lower()), None)
        hit1 += pos == 1
        hit3 += pos is not None
        mrr += 1 / pos if pos else 0
        if verbose and pos != 1:
            print(f"  ✗ {q['q']!r} -> rank {pos} | top: {res['hits'][0]['section']}")
    refused = sum(not ix.search(q["q"])["answerable"] for q in out_scope)
    wrongly_refused = sum(not ix.search(q["q"])["answerable"] for q in in_scope)
    n = len(in_scope)
    report = {"questions": n, "hit@1": round(hit1 / n, 3), "hit@3": round(hit3 / n, 3), "MRR": round(mrr / n, 3),
              "out_of_scope_refused": f"{refused}/{len(out_scope)}",
              "in_scope_wrongly_refused": f"{wrongly_refused}/{n}"}
    return report


def main():
    if len(sys.argv) < 2:
        print(__doc__)
        return
    if sys.argv[1] == "build":
        ix = build_index()
        print(f"Indexed {len(ix.chunks)} chunks from {len({c.source for c in ix.chunks})} files "
              f"({ix.embed.kind} embeddings) -> {INDEX_FILE.name}")
        return
    ix = FAQIndex.load(INDEX_FILE) if INDEX_FILE.exists() else build_index()
    if sys.argv[1] == "eval":
        print(json.dumps(evaluate(ix), indent=2))
        return
    res = ix.search(" ".join(sys.argv[1:]))
    if not res["answerable"]:
        print("🤷 Nothing close enough in the documents: the robot should call staff.")
    for h in res["hits"]:
        print(f"[{h['rank']}] {h['source']} · {h['section']}  (sim {h['similarity']}, bm25 {h['keyword_score']})")
        print(f"    {h['text'][:200]}")


if __name__ == "__main__":
    main()
