"""Download training text: small samples of the same openly licensed data the video used.

    python get_data.py                 all four sets, about 5 MB each
    python get_data.py youtube 2       just YouTube, about 2 MB

Each set becomes one text file in ../data/ (shared by homework/ and solutions/), one document per block,
separated by a blank line and a line with only "<|doc|>". Nothing here is yours to republish, so data/ is
never shared or put on GitHub.

Sources (all on Hugging Face, all free and openly licensed):
  youtube   Common Pile, YouTube Commons: transcripts of Creative Commons YouTube videos
  stack     Common Pile, Stack Exchange: questions and answers (CC BY-SA)
  wiki      Wikipedia, English (CC BY-SA)
  simple    Wikipedia, Simple English: written for kids and learners (CC BY-SA)
"""

import json
import random
import sys
import time
import urllib.request
from pathlib import Path

DATA = Path(__file__).resolve().parent.parent / "data"
API = "https://datasets-server.huggingface.co/rows?dataset={ds}&config={cfg}&split=train&offset={off}&length={n}"
SETS = {
    "youtube": ("common-pile/youtube_filtered", "default", 245_000),
    "stack": ("common-pile/stackexchange_filtered", "default", 1_000_000),
    "wiki": ("wikimedia/wikipedia", "20231101.en", 6_400_000),
    "simple": ("wikimedia/wikipedia", "20231101.simple", 240_000),
}
SEP = "\n\n<|doc|>\n"
MAX_DOC = 4000          # characters kept per document, so one long video can't fill the whole file


def fetch(ds, cfg, off, n=100, tries=5):
    url = API.format(ds=ds.replace("/", "%2F"), cfg=cfg, off=off, n=n)
    for i in range(tries):
        try:
            with urllib.request.urlopen(url, timeout=60) as r:
                return [row["row"]["text"] for row in json.load(r)["rows"]]
        except Exception as e:
            print(f"   (server busy: {e}; retrying)")
            time.sleep(3 * (i + 1))
    return []


def download(name, mb=5.0, seed=0):
    ds, cfg, total = SETS[name]
    rng, docs, size = random.Random(seed), [], 0
    print(f"{name}: downloading about {mb:g} MB from {ds} ...")
    while size < mb * 1e6:
        for text in fetch(ds, cfg, rng.randrange(0, total - 100)):
            text = text.strip()[:MAX_DOC]
            if len(text) > 200:
                docs.append(text)
                size += len(text.encode())
        print(f"   {size / 1e6:.1f} MB, {len(docs)} documents")
        time.sleep(0.5)
    DATA.mkdir(exist_ok=True)
    out = DATA / f"{name}.txt"
    out.write_text(SEP.join(docs))
    print(f"   saved {out}")


if __name__ == "__main__":
    names = [a for a in sys.argv[1:] if a in SETS] or list(SETS)
    mb = next((float(a) for a in sys.argv[1:] if a.replace(".", "").isdigit()), 5.0)
    for n in names:
        download(n, mb)
