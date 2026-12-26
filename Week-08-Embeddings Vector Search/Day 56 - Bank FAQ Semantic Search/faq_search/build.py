"""Build (or rebuild) the index from knowledge/ + any downloaded sources."""
import csv
from pathlib import Path

from faq_search.index import FAQIndex
from faq_search.loader import load_folder

ROOT = Path(__file__).resolve().parents[1]
KNOWLEDGE = ROOT / "knowledge"                   # my own notes (in git)
DOWNLOADED = ROOT / "data" / "sources"           # public PDFs/pages (git-ignored)
INDEX_FILE = ROOT / "data" / "faq_index.joblib"
BANKING77 = ROOT.parent / "data" / "banking77_train.csv"   # from Day 53, if present


def build_index(save: bool = True) -> FAQIndex:
    chunks = load_folder(KNOWLEDGE, DOWNLOADED)
    # extra bank questions teach the local embedder how customers talk (only used if present)
    extra = [r["text"] for r in csv.DictReader(open(BANKING77, encoding="utf-8"))] if BANKING77.exists() else []
    ix = FAQIndex(chunks, extra_fit_texts=extra)
    if save:
        ix.save(INDEX_FILE)
    return ix
