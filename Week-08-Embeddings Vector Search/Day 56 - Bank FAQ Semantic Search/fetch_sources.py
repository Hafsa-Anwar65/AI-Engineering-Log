"""Download the public documents listed in sources.yaml into data/sources/ (git-ignored).

    python fetch_sources.py && python search.py build
"""
import re
import urllib.request
from pathlib import Path

import yaml

ROOT = Path(__file__).parent
OUT = ROOT / "data" / "sources"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    for item in yaml.safe_load(open(ROOT / "sources.yaml")):
        url = item["url"]
        ext = ".pdf" if url.lower().endswith(".pdf") else ".html"
        dest = OUT / (re.sub(r"[^A-Za-z0-9]+", "_", item["name"]).strip("_") + ext)
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (learning project)"})
            dest.write_bytes(urllib.request.urlopen(req, timeout=30).read())
            print(f"saved {dest.name}")
        except Exception as err:
            print(f"could not download {item['name']}: {err}")


if __name__ == "__main__":
    main()
