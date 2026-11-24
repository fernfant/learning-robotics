"""Lesson 12 (capstone): YOUR dedicated model. Pick a topic, collect its text, teach your model to be an expert.

Big labs do this in two stages, and so will you:
  1. PRE-TRAINING: learn English in general from lots of mixed text (a 15-minute "base" model). Expensive, done once.
  2. FINE-TUNING: keep training that model, gently (smaller learning rate, a few minutes), on text about ONE topic.
     It keeps its English and becomes a specialist. Starting from scratch on so little text would just memorise it.

    python lesson12_my_model.py space                    download Simple Wikipedia pages about space, fine-tune, compare
    python lesson12_my_model.py space "The Sun is"       ...and choose what it starts writing from
    python lesson12_my_model.py dinosaurs --name dino    any topic you like; your model is saved as runs/dino.pt
You can also put your OWN .txt files (stories you wrote, notes, a book that's out of copyright) in data/mine/:
    python lesson12_my_model.py --mine
"""

import json
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request

import torch

from lesson02_tokens import Tokenizer
from lesson03_data import DOC, clean, get_tokenizer, split
from lesson07_train import estimate_loss, load_model, train
from paths import DATA, RUNS

WIKI = "https://simple.wikipedia.org/w/api.php?"


# ---------------- YOUR HOMEWORK ----------------

def keep_article(text, min_words=80):
    """Should this article go into your topic's training text? Keep it only if it has at least min_words words
    (text.split()) AND isn't a list page (its first line doesn't start with "List of")."""
    # BEGIN SOLUTION
    return len(text.split()) >= min_words and not text.lstrip().startswith("List of")
    # END SOLUTION


def model_card(name, topic, before, after, params, steps):
    """A short description of your model, the way real labs publish one. Return a string with at least these
    lines (fill in the numbers; round losses to 2 decimals):
        Model: <name>
        Topic: <topic>
        Size: <params> numbers
        Fine-tuned for <steps> steps from the 'base' model
        Loss on unseen <topic> text: <before> before, <after> after"""
    # BEGIN SOLUTION
    return (f"Model: {name}\nTopic: {topic}\nSize: {params:,} numbers\n"
            f"Fine-tuned for {steps} steps from the 'base' model\n"
            f"Loss on unseen {topic} text: {before:.2f} before, {after:.2f} after\n")
    # END SOLUTION


# ---------------- provided ----------------

def wiki(params, tries=6):
    """One request to Wikipedia. If it says "too many requests" (429), wait longer each time and try again."""
    url = WIKI + urllib.parse.urlencode({**params, "format": "json"})
    req = urllib.request.Request(url, headers={"User-Agent": "build-your-own-llm course (learning project)"})
    for i in range(tries):
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                return json.load(r)
        except urllib.error.HTTPError as e:
            if e.code != 429 or i == tries - 1:
                raise
            wait = int(e.headers.get("Retry-After") or 5 * 2 ** i)
            print(f"   (Wikipedia says slow down; waiting {wait} s)")
            time.sleep(wait)


def fetch_topic(topic, n=80):
    """Search Simple English Wikipedia for the topic and download up to n articles as plain text, one at a time
    (Wikipedia only sends one whole article per request), politely, with a one-second pause between them (about a minute and a half for 80)."""
    hits = wiki({"action": "query", "list": "search", "srsearch": topic, "srlimit": n})["query"]["search"]
    texts = []
    for i, h in enumerate(hits):
        pages = wiki({"action": "query", "prop": "extracts", "explaintext": 1, "titles": h["title"]})["query"]["pages"]
        texts += [p.get("extract", "") for p in pages.values()]
        if (i + 1) % 20 == 0:
            print(f"   {i + 1} of {len(hits)} articles")
        time.sleep(1)
    return [clean(t) for t in texts if keep_article(t)]


def make_topic_set(name, docs):
    """Save the topic's text and tokens like any other set, so train() can use it."""
    (DATA / f"{name}.txt").write_text(DOC.join(docs))
    tok, ids = get_tokenizer(), []
    for d in docs:
        ids += tok.encode(d) + [0]
    tr, va = split(ids)
    torch.save({"train": torch.tensor(tr, dtype=torch.int16), "val": torch.tensor(va, dtype=torch.int16)}, RUNS / f"tokens_{name}.pt")
    return len(ids)


def finetune_steps(n_tokens, batch=32, block=256, epochs=10):
    """Read the topic text about 10 times over. On 59,000 tokens of space text we measured the loss on unseen space
    text: 4.31 before, 3.76 after 30 steps, 3.63 after 80, 3.59 after 200. Most of the gain comes early."""
    return max(30, min(600, int(epochs * n_tokens / (batch * block))))


if __name__ == "__main__":
    from lesson03_data import tokens
    from lesson08_generate import generate
    from lesson10_data_matters import MIXED
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    name = sys.argv[sys.argv.index("--name") + 1] if "--name" in sys.argv else None
    if "--mine" in sys.argv:
        topic = "mine"
        docs = [clean(p.read_text()) for p in sorted((DATA / "mine").glob("*.txt"))]
    else:
        topic = args[0] if args else "space"
        print(f"downloading Simple Wikipedia articles about '{topic}' (a minute or two)...")
        docs = fetch_topic(topic)
    name = name or re.sub(r"\W+", "_", topic.lower())
    set_name = f"topic_{name}"
    n = make_topic_set(set_name, docs)
    print(f"{len(docs)} articles, {n:,} tokens of {topic} text")
    if not (RUNS / "base.pt").exists():
        print("\nFirst, a general 'base' model that knows some English: about 15-20 minutes on all four sets (only once).")
        train(MIXED, minutes=15, name="base", quiet=True)
    base, _ = load_model("base")
    dev = next(base.parameters()).device
    val = tokens(set_name)[1]
    before = estimate_loss(base, val, base.c.block, dev=dev)
    prompt = args[1] if len(args) > 1 else f"The {topic}"
    print(f"\nBEFORE (the general 'base' model): {generate(base, prompt, n=50, seed=0)}")
    steps = finetune_steps(n)
    print(f"\nfine-tuning for {steps} steps (about 10 read-throughs of your topic text)...")
    train({set_name: 0.8, "simple": 0.2}, steps=steps, lr=3e-4, init="base", name=name, quiet=True)
    model, _ = load_model(name)
    after = estimate_loss(model, val, model.c.block, dev=dev)
    print(f"\nAFTER (your '{name}' model): {generate(model, prompt, n=50, seed=0)}")
    card = model_card(name, topic, before, after, sum(p.numel() for p in model.parameters()), steps)
    (RUNS / f"{name}_card.txt").write_text(card)
    print("\n" + card)
