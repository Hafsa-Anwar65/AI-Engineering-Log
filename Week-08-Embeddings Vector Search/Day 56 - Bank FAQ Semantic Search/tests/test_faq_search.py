from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from faq_search.build import build_index
from faq_search.index import BM25, rrf
from faq_search.loader import markdown_chunks, paragraph_chunks, read_text

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def ix():
    return build_index(save=False)


def test_markdown_chunks_keep_parent_heading():
    text = "# Guide\n## Cards\n### Lost card\nBlock it now.\nCall us.\n### Limits\nRs. 50,000 a day.\n"
    chunks = markdown_chunks(text, "g.md")
    assert [c.section for c in chunks] == ["Cards > Lost card", "Cards > Limits"]
    assert chunks[0].text == "Cards > Lost card: Block it now. Call us."


def test_paragraph_chunks_overlap_and_pages():
    paras = [f"Paragraph number {i} " + "x" * 300 for i in range(4)]
    text = "<<page 1>>\n" + "\n\n".join(paras[:2]) + "\n\n<<page 2>>\n" + "\n\n".join(paras[2:])
    chunks = paragraph_chunks(text, "doc.pdf", max_chars=700)
    assert len(chunks) >= 2
    assert "Paragraph number 1" in chunks[0].text and "Paragraph number 1" in chunks[1].text   # overlap
    assert chunks[-1].section == "page 2"


def test_html_is_stripped(tmp_path):
    p = tmp_path / "page.html"
    p.write_text("<html><script>x=1</script><p>Complain to the CMU &amp; then BMP</p></html>")
    text = read_text(p)
    assert "Complain to the CMU & then BMP" in text and "script" not in text


def test_bm25_and_rrf():
    bm = BM25(["card swallowed by atm", "branch hours on saturday", "lost card block"])
    assert bm.scores("atm swallowed my card").argmax() == 0
    assert [i for i, _ in rrf([0, 1, 2], [2, 0, 1])][0] == 0      # 0 is 1st and 2nd -> wins


def test_search_finds_answers_with_sources(ix):
    res = ix.search("the machine ate my card")
    assert res["answerable"] and res["hits"][0]["section"] == "Cards > Card swallowed by an ATM"
    res = ix.search("where do I complain first about my bank")
    assert res["hits"][0]["source"] == "consumer_rights_notes.md"


def test_out_of_scope_is_refused(ix):
    assert not ix.search("how do I bake a chocolate cake")["answerable"]


def test_quality_does_not_drop(ix):
    from search import evaluate
    report = evaluate(ix, verbose=False)
    assert report["hit@3"] >= 0.8 and report["MRR"] >= 0.6      # today: 0.846 and 0.686


def test_api(ix, monkeypatch):
    import faq_search.api as api
    monkeypatch.setattr(api, "_index", ix)
    c = TestClient(api.app)
    r = c.get("/search", params={"q": "are you open on saturday", "k": 2})
    assert r.status_code == 200 and len(r.json()["hits"]) == 2
    assert "13:30" in r.json()["hits"][0]["text"]
    assert c.get("/search", params={"q": "x"}).status_code == 422
    assert c.get("/health").json()["chunks"] == len(ix.chunks)
