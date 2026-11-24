"""Check course pages: unclosed tags, duplicate ids, broken local links and anchors, JS syntax (needs node).

    python3 tools/validate.py                 every page
    python3 tools/validate.py topics/28-*/*.html
"""

import re
import subprocess
import sys
import tempfile
from html.parser import HTMLParser
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
VOID = {"area", "base", "br", "col", "embed", "hr", "img", "input", "link", "meta", "source", "track", "wbr",
        "path", "circle", "rect", "line", "polyline", "polygon", "ellipse", "stop", "use"}


class P(HTMLParser):
    def __init__(s):
        super().__init__()
        s.stack, s.errs, s.ids, s.links, s.scripts, s.inscript = [], [], {}, [], [], False

    def handle_starttag(s, tag, attrs):
        a = dict(attrs)
        if "id" in a:
            s.ids[a["id"]] = s.ids.get(a["id"], 0) + 1
        if tag == "a" and a.get("href"):
            s.links.append(a["href"])
        if tag == "script" and not a.get("src") and a.get("type", "text/javascript") in ("text/javascript", "module"):
            s.inscript, s.buf = True, ""
        if tag not in VOID:
            s.stack.append((tag, s.getpos()))

    def handle_startendtag(s, tag, attrs):
        a = dict(attrs)
        if "id" in a:
            s.ids[a["id"]] = s.ids.get(a["id"], 0) + 1

    def handle_endtag(s, tag):
        if tag == "script" and s.inscript:
            s.scripts.append(s.buf)
            s.inscript = False
        if tag in VOID:
            return
        if not s.stack:
            s.errs.append(f"stray </{tag}> at {s.getpos()}")
            return
        if s.stack[-1][0] == tag:
            s.stack.pop()
            return
        names = [t for t, _ in s.stack]
        if tag in names:
            while s.stack[-1][0] != tag:
                t, pos = s.stack.pop()
                if t not in ("p", "li", "td", "tr", "th", "dt", "dd", "option"):
                    s.errs.append(f"unclosed <{t}> at {pos} (closed by </{tag}>)")
            s.stack.pop()
        else:
            s.errs.append(f"stray </{tag}> at {s.getpos()}")

    def handle_data(s, d):
        if s.inscript:
            s.buf += d


cache = {}


def parsed(path):
    if path not in cache:
        p = P()
        p.feed(path.read_text())
        cache[path] = p
    return cache[path]


def check(path):
    p = parsed(path)
    errs = list(p.errs)
    errs += [f"unclosed <{t}> at {pos}" for t, pos in p.stack if t not in ("p", "li", "html", "body")]
    errs += [f"duplicate id {i}" for i, n in p.ids.items() if n > 1]
    for href in p.links:
        if re.match(r"^(https?:|mailto:|javascript:)", href):
            continue
        file, _, anchor = href.partition("#")
        target = (path.parent / file).resolve() if file else path
        if not target.exists():
            errs.append(f"broken link {href}")
        elif anchor and target.suffix == ".html" and anchor not in parsed(target).ids:
            errs.append(f"missing anchor {href}")
    for i, js in enumerate(p.scripts):
        with tempfile.NamedTemporaryFile("w", suffix=".js", delete=False) as f:
            f.write(js)
        r = subprocess.run(["node", "--check", f.name], capture_output=True, text=True)
        if r.returncode:
            errs.append(f"script {i}: {r.stderr.strip()[-200:]}")
    return errs


if __name__ == "__main__":
    pages = [Path(a).resolve() for a in sys.argv[1:]] or sorted(ROOT.rglob("*.html"))
    bad = 0
    for pg in pages:
        if "sources" in pg.parts or ".venv" in str(pg):
            continue
        e = check(pg)
        if e:
            bad += 1
            print(pg.relative_to(ROOT), *e[:8], sep="\n  ")
    print(f"{len(pages)} pages, {bad} with problems")
