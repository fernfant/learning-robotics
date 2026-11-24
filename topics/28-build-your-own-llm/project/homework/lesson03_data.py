"""Lesson 3: your data. Clean it, split it, and turn it all into tokens, once.

An LLM is only as good as what it reads. The video's whole experiment is this lesson: same model, different
text, very different "personality". Here you:
  1. look at the four sets you downloaded (get_data.py): YouTube talk, Wikipedia, Simple Wikipedia, Stack Exchange
  2. clean the text a little
  3. train ONE tokenizer on a bit of every set (so every model you build speaks the same "token language")
  4. turn every set into tokens and keep 10% aside that the model never trains on (the VALIDATION set),
     so you can tell real learning from memorising.
"""

import re

import torch

from lesson02_tokens import Tokenizer, train_bpe
from paths import DATA, RUNS

SETS = ["simple", "wiki", "youtube", "stack"]
VOCAB = 4096
DOC = "\n\n<|doc|>\n"


# ---------------- YOUR HOMEWORK ----------------

def clean(text):
    """Tidy one document:
      - turn every run of 3 or more newlines into exactly 2 (a blank line)
      - turn every run of 2 or more spaces into 1 space
      - strip spaces and newlines from both ends
    clean("  Hi   there\\n\\n\\n\\nbye ") -> "Hi there\\n\\nbye".  Hint: re.sub(r"\\n{3,}", "\\n\\n", text)."""
    # TODO: write this part. Read the docstring above carefully.
    raise NotImplementedError("Lesson 3: write this function")


def split(ids, val_fraction=0.1):
    """Split a list of token ids into (train, val): the LAST val_fraction of the list is val.
    split(list(range(10)), 0.2) -> ([0, 1, 2, 3, 4, 5, 6, 7], [8, 9]).  Use int(len(ids) * (1 - val_fraction))."""
    # TODO: write this part. Read the docstring above carefully.
    raise NotImplementedError("Lesson 3: write this function")


def chars_per_token(text, ids):
    """How many characters each token covers on average (len(text) / len(ids)). Higher = a better tokenizer
    for this text. Return 0 if ids is empty."""
    # TODO: write this part. Read the docstring above carefully.
    raise NotImplementedError("Lesson 3: write this function")


# ---------------- provided ----------------

def documents(name):
    return [clean(d) for d in (DATA / f"{name}.txt").read_text().split(DOC) if d.strip()]


def get_tokenizer(vocab=VOCAB, sample=300_000):
    """Your tokenizer, trained once on `sample` characters from each set, then saved to runs/tokenizer.json."""
    path = RUNS / "tokenizer.json"
    if path.exists():
        return Tokenizer.load(path)
    text = "".join("\n\n".join(documents(n))[:sample] for n in SETS if (DATA / f"{n}.txt").exists())
    print(f"training a {vocab}-token tokenizer on {len(text):,} characters (a few minutes, only once)...")
    tok = Tokenizer(train_bpe(text, vocab))
    tok.save(path)
    return tok


def tokens(name):
    """(train, val) token tensors for one set, made once and saved in runs/. The end of each document gets
    token 0 as a separator (byte 0 never appears in normal text), so the model learns where documents end."""
    path = RUNS / f"tokens_{name}.pt"
    if not path.exists():
        tok, ids = get_tokenizer(), []
        for d in documents(name):
            ids += tok.encode(d) + [0]
        train, val = split(ids)
        torch.save({"train": torch.tensor(train, dtype=torch.int16), "val": torch.tensor(val, dtype=torch.int16)}, path)
    d = torch.load(path)
    return d["train"].long(), d["val"].long()


if __name__ == "__main__":
    tok = get_tokenizer()
    print(f"{'set':8} {'documents':>9} {'characters':>11} {'tokens':>10} {'chars/token':>11}   a peek")
    for n in SETS:
        if not (DATA / f"{n}.txt").exists():
            print(f"{n:8} (not downloaded: run get_data.py {n})")
            continue
        docs = documents(n)
        text = "\n\n".join(docs)
        train, val = tokens(n)
        peek = docs[1][:60].replace("\n", " ")
        print(f"{n:8} {len(docs):>9,} {len(text):>11,} {len(train) + len(val):>10,} "
              f"{chars_per_token(text[:200_000], tok.encode(text[:200_000])):>11.2f}   {peek}...")
    print("\nHow your tokenizer cuts up a sentence:")
    print("  ", tok.show("The robot picked up the ball and said: hello world!"))
