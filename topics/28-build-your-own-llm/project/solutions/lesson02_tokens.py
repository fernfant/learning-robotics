"""Lesson 2: turning text into numbers. Build your own tokenizer (byte-pair encoding, BPE).

A model can only do maths on numbers, so text must become a list of whole numbers ("tokens").
  Letters as tokens:   "robot" -> r o b o t      (5 tokens; tiny vocabulary; very long sequences)
  Words as tokens:     "robot" -> robot          (1 token; but millions of words, and new words break it)
  BPE (what GPT uses): start with letters (really, bytes), then repeatedly glue the most common neighbouring
                       pair into a new token. " the" becomes one token fast; a rare word stays in pieces.
You'll train your own BPE on your data. Its list of merges IS your tokenizer, saved to a small file.

Every computer stores text as bytes (numbers 0-255): "A" is 65, "é" is two bytes. So we start with 256 tokens,
one per byte, which means ANY text works, even emoji.
"""

import json
import re
from collections import Counter
from pathlib import Path

# Splits text into word-ish chunks, keeping the space in front: "Hi there!" -> ["Hi", " there", "!"].
# Merges never cross a chunk, so " the" can become a token but "e t" can't (that's what GPT-2 does too).
CHUNK = re.compile(r" ?[A-Za-z]+| ?[0-9]{1,3}| ?[^\sA-Za-z0-9]+|\s+(?!\S)|\s+")


# ---------------- YOUR HOMEWORK ----------------

def to_bytes(text):
    """The starting tokens: the text's bytes as a list of numbers. to_bytes("Hi") -> [72, 105].
    Hint: list(text.encode("utf-8"))."""
    # BEGIN SOLUTION
    return list(text.encode("utf-8"))
    # END SOLUTION


def pair_counts(words):
    """words is a dict: tuple of token ids -> how many times that chunk appears in the text.
    Count every pair of NEIGHBOURING ids, weighted by how often its chunk appears.
        {(1, 2, 3): 10, (2, 3): 4}  ->  {(1, 2): 10, (2, 3): 14}
    Return a Counter (or dict) of pair -> count."""
    # BEGIN SOLUTION
    counts = Counter()
    for ids, n in words.items():
        for pair in zip(ids, ids[1:]):
            counts[pair] += n
    return counts
    # END SOLUTION


def merge(ids, pair, new_id):
    """Replace every place where pair appears next to each other in ids with new_id. Go left to right, and
    don't overlap:  merge([1, 2, 3, 1, 2], (1, 2), 9) -> [9, 3, 9]   merge([5, 5, 5], (5, 5), 7) -> [7, 5]
    Return a NEW list (or tuple) of ids."""
    # BEGIN SOLUTION
    out, i = [], 0
    while i < len(ids):
        if i < len(ids) - 1 and (ids[i], ids[i + 1]) == pair:
            out.append(new_id)
            i += 2
        else:
            out.append(ids[i])
            i += 1
    return out
    # END SOLUTION


def train_bpe(text, vocab_size, verbose=False):
    """Learn merges until there are vocab_size tokens (256 bytes + the merges).
      1. Split the text into chunks with CHUNK.findall(text); count each chunk's bytes: {tuple(to_bytes(c)): count}.
      2. Repeat (vocab_size - 256) times: find the most common pair (pair_counts), give it the next id
         (256, 257, ...), record it, and merge it inside every chunk.
    Return the list of merges, in order: [((a, b), new_id), ...]. Stop early if no pair is left."""
    # BEGIN SOLUTION
    words = Counter(tuple(to_bytes(c)) for c in CHUNK.findall(text))
    merges = []
    for new_id in range(256, vocab_size):
        counts = pair_counts(words)
        if not counts:
            break
        pair = max(counts, key=counts.get)
        merges.append((pair, new_id))
        merged = Counter()
        for ids, n in words.items():
            merged[tuple(merge(ids, pair, new_id)) if pair[0] in ids else ids] += n
        words = merged
        if verbose and (new_id - 255) % 200 == 0:
            print(f"   {new_id + 1} tokens; latest merge {pair} -> {new_id}")
    return merges
    # END SOLUTION


# ---------------- provided: a tokenizer object built from your merges ----------------

class Tokenizer:
    def __init__(self, merges):
        self.merges = [(tuple(p), i) for p, i in merges]
        self.rank = {p: i for p, i in self.merges}
        self.pieces = {i: bytes([i]) for i in range(256)}
        for (a, b), i in self.merges:
            self.pieces[i] = self.pieces[a] + self.pieces[b]
        self.cache = {}

    @property
    def vocab_size(self):
        return 256 + len(self.merges)

    def encode_chunk(self, chunk):
        if chunk not in self.cache:
            ids = to_bytes(chunk)
            while len(ids) > 1:
                pair = min(zip(ids, ids[1:]), key=lambda p: self.rank.get(p, 1e9))
                if pair not in self.rank:
                    break
                ids = merge(ids, pair, self.rank[pair])
            self.cache[chunk] = list(ids)
        return self.cache[chunk]

    def encode(self, text):
        return [t for c in CHUNK.findall(text) for t in self.encode_chunk(c)]

    def decode(self, ids):
        return b"".join(self.pieces[i] for i in ids).decode("utf-8", errors="replace")

    def show(self, text):
        """How the text is cut up: "Hello there" -> Hello| there"""
        return "|".join(self.decode([i]) for i in self.encode(text))

    def save(self, path):
        Path(path).write_text(json.dumps(self.merges))

    @classmethod
    def load(cls, path):
        return cls(json.loads(Path(path).read_text()))


if __name__ == "__main__":
    import time
    from paths import DATA
    sample = "the robot picked up the red block and put the red block in the bin"
    print("1) BYTES:", to_bytes("Hi robot! é"), " <- 'é' is two bytes")
    tok = Tokenizer(train_bpe(sample, 256 + 20))
    print("2) 20 merges learned from one sentence:", tok.show(sample))
    text = (DATA / "simple.txt").read_text()[:300_000] if (DATA / "simple.txt").exists() else sample * 50
    t = time.time()
    tok = Tokenizer(train_bpe(text, 512, verbose=True))
    print(f"3) 256 merges learned from {len(text):,} characters in {time.time() - t:.0f} s")
    for s in ["The robot picked up the ball.", "Photosynthesis happens in leaves.", "Zxqv blorp!"]:
        n = len(tok.encode(s))
        print(f"   {tok.show(s)}   ({len(s)} letters -> {n} tokens)")
