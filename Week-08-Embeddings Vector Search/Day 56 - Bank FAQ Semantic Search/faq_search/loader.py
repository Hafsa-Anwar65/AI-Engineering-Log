"""Load documents (.md, .txt, .html, .pdf) and cut them into chunks."""
import html
import re
from dataclasses import dataclass
from pathlib import Path


@dataclass
class Chunk:
    text: str          # what gets searched (title path + body)
    source: str        # file name
    section: str       # "Cards > Lost or stolen card", or "page 3"


def read_text(path: Path) -> str:
    if path.suffix.lower() == ".pdf":
        from pypdf import PdfReader                    # pip install pypdf
        return "\n\n".join(f"<<page {i + 1}>>\n" + (p.extract_text() or "")
                           for i, p in enumerate(PdfReader(path).pages))
    text = path.read_text(encoding="utf-8", errors="ignore")
    if path.suffix.lower() in {".html", ".htm", ".asp"}:
        text = re.sub(r"(?is)<(script|style).*?</\1>", " ", text)
        text = re.sub(r"(?i)<br\s*/?>|</p>|</li>|</h\d>", "\n\n", text)
        text = html.unescape(re.sub(r"<[^>]+>", " ", text))
    return text


def markdown_chunks(text: str, source: str) -> list[Chunk]:
    """One chunk per ### section, prefixed with its ## parent (Day 55's winner)."""
    chunks, parent, title, lines = [], "", None, []

    def flush():
        if title and lines:
            sec = f"{parent} > {title}" if parent else title
            chunks.append(Chunk(f"{sec}: " + " ".join(lines), source, sec))

    for line in text.splitlines():
        if line.startswith("## "):
            flush(); parent, title, lines = line[3:].strip(), None, []
        elif line.startswith("### "):
            flush(); title, lines = line[4:].strip(), []
        elif line.strip() and title:
            lines.append(line.strip())
    flush()
    return chunks


def paragraph_chunks(text: str, source: str, max_chars: int = 800) -> list[Chunk]:
    """For PDFs/web pages with no markdown headings: pack paragraphs up to max_chars,
    repeating the last paragraph in the next chunk (overlap) so answers aren't cut."""
    page, paras = "1", []
    for block in re.split(r"\n\s*\n", text):
        m = re.match(r"<<page (\d+)>>", block.strip())
        if m:
            page = m.group(1)
            block = block.strip()[m.end():]
        block = re.sub(r"\s+", " ", block).strip()
        if len(block) > 20:
            paras.append((page, block))
    chunks, current = [], []                          # current = [(page, paragraph), ...]
    for page, p in paras:
        if current and sum(len(x) for _, x in current) + len(p) > max_chars:
            chunks.append(Chunk(" ".join(x for _, x in current), source, f"page {current[0][0]}"))
            current = current[-1:]                    # overlap: carry one paragraph over
        current.append((page, p))
    if current:
        chunks.append(Chunk(" ".join(x for _, x in current), source, f"page {current[0][0]}"))
    return chunks


def load_folder(*folders: Path) -> list[Chunk]:
    chunks = []
    for folder in folders:
        if not folder.exists():
            continue
        for path in sorted(folder.rglob("*")):
            if path.suffix.lower() not in {".md", ".txt", ".html", ".htm", ".asp", ".pdf"}:
                continue
            text = read_text(path)
            got = markdown_chunks(text, path.name) if path.suffix.lower() == ".md" else []
            chunks.extend(got or paragraph_chunks(text, path.name))
    return chunks
