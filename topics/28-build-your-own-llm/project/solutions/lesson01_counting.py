"""Lesson 1: the world's simplest language model. Guess the next letter by COUNTING.

Every LLM does one job: given some text, guess what comes next. The simplest way: read lots of words and count,
for every letter, which letter tends to follow it. "q" is almost always followed by "u". After "t", "h" is common.
That table of counts IS a model (a "bigram" model: it looks at pairs). To invent a new word: start at the
beginning, roll a weighted dice using the counts, add the letter, and repeat until it picks "end".

We mark the start and end of each word with "." so the model learns how words begin and finish:
    "cat"  ->  pairs  (".", "c") ("c", "a") ("a", "t") ("t", ".")
No PyTorch yet: plain Python.
"""

import math
import random
import re
from collections import Counter, defaultdict


# ---------------- YOUR HOMEWORK ----------------

def count_pairs(words):
    """Count every neighbouring pair of letters, with "." at the start and end of each word.
    count_pairs(["hi"]) -> {".": {"h": 1}, "h": {"i": 1}, "i": {".": 1}}
    Return a dict: letter -> Counter (or dict) of next letter -> count."""
    # BEGIN SOLUTION
    counts = defaultdict(Counter)
    for w in words:
        w = "." + w + "."
        for a, b in zip(w, w[1:]):
            counts[a][b] += 1
    return counts
    # END SOLUTION


def next_probs(counts, letter):
    """Turn the counts after `letter` into probabilities that add up to 1.
    If after "q" we counted {"u": 9, "a": 1}, return {"u": 0.9, "a": 0.1}."""
    # BEGIN SOLUTION
    row = counts[letter]
    total = sum(row.values())
    return {k: v / total for k, v in row.items()}
    # END SOLUTION


def make_word(counts, rng, max_len=15):
    """Invent a word: start from ".", repeatedly pick the next letter with
    rng.choices(list(p), weights=list(p.values()))[0]  where p = next_probs(counts, current letter),
    stop when it picks "." (or the word reaches max_len letters). Return the word without the dots."""
    # BEGIN SOLUTION
    word, cur = "", "."
    while len(word) < max_len:
        p = next_probs(counts, cur)
        cur = rng.choices(list(p), weights=list(p.values()))[0]
        if cur == ".":
            break
        word += cur
    return word
    # END SOLUTION


def surprise(counts, word):
    """How surprised is the model by this word? For every pair (with the dots), take -log(probability of the next
    letter), and return the AVERAGE. A pair the model has never seen counts as probability 1e-6.
    Low = "that looks like a normal word to me"; high = "weird!". This number is called the LOSS, and lowering
    it is how every LLM learns."""
    # BEGIN SOLUTION
    w = "." + word + "."
    total = 0.0
    for a, b in zip(w, w[1:]):
        total += -math.log(next_probs(counts, a).get(b, 1e-6) if counts[a] else 1e-6)
    return total / (len(w) - 1)
    # END SOLUTION


# ---------------- provided ----------------

def load_words(path, n=200_000):
    text = open(path, encoding="utf-8").read()[:3_000_000].lower()
    return re.findall(r"[a-z]{2,}", text)[:n]


if __name__ == "__main__":
    from paths import DATA
    path = DATA / "simple.txt"
    words = load_words(path) if path.exists() else "the robot can see the cat and the hat on the mat".split() * 100
    counts = count_pairs(words)
    print(f"Counted letter pairs in {len(words):,} words.\n")
    for letter in "qth":
        top = sorted(next_probs(counts, letter).items(), key=lambda kv: -kv[1])[:4]
        print(f"   after '{letter}': " + ", ".join(f"{k} {p:.0%}" for k, p in top))
    rng = random.Random(1)
    print("\nTen brand-new words, invented by counting:")
    print("   " + ", ".join(make_word(counts, rng) for _ in range(10)))
    print("\nHow surprised is it? (lower = more word-like)")
    for w in ["the", "robot", "banana", "xqzvk"]:
        print(f"   {w:8} {surprise(counts, w):.2f}")
