"""Lesson 10: the video's experiment. Same model, different reading, different "person".

Green Code trained three identical models: one on YouTube transcripts, one on Wikipedia, one on Stack Exchange.
Same architecture, same budget. Only the DATA changed. You'll do exactly that, smaller, then:
  - ask each one to finish "Hi, my name is"
  - test every model on every kind of text (a CROSS TABLE): a model is least surprised by text like its own
  - train one more on ALL of it mixed (the video's Anton 2.1) and see if it's the best all-rounder

    python lesson10_data_matters.py 5      5 minutes per model (about 20 minutes in all)
"""

import math
import sys

from lesson03_data import tokens
from lesson07_train import estimate_loss, load_model, train

READERS = {"only_youtube": "youtube", "only_wiki": "wiki", "only_stack": "stack"}
MIXED = {"youtube": 0.25, "wiki": 0.25, "stack": 0.25, "simple": 0.25}


# ---------------- YOUR HOMEWORK ----------------

def perplexity(loss):
    """Turn a loss into "how many tokens it's choosing between", which is easier to imagine: e ** loss.
    perplexity(math.log(10)) -> 10.0: as unsure as picking from 10 equally likely tokens."""
    # TODO: write this part. Read the docstring above carefully.
    raise NotImplementedError("Lesson 10: write this function")


def cross_table(losses):
    """losses: dict (model_name, set_name) -> loss. For every set, which model is LEAST surprised by it?
    Return a dict set_name -> model_name with the lowest loss on that set."""
    # TODO: write this part. Read the docstring above carefully.
    raise NotImplementedError("Lesson 10: write this function")


# ---------------- provided ----------------

def measure(models, sets):
    losses = {}
    for m in models:
        model, ck = load_model(m)
        dev = next(model.parameters()).device
        for s in sets:
            losses[(m, s)] = estimate_loss(model, tokens(s)[1], model.c.block, dev=dev)
    return losses


if __name__ == "__main__":
    from lesson08_generate import generate
    minutes = float(sys.argv[1]) if len(sys.argv) > 1 else 5
    for name, s in READERS.items():
        print(f"\n=== training {name} on {s} for {minutes:g} minutes")
        train(s, minutes=minutes, name=name, quiet=True)
    print(f"\n=== training mixed on all four sets for {minutes:g} minutes")
    train(MIXED, minutes=minutes, name="mixed", quiet=True)
    models = list(READERS) + ["mixed"]
    sets = ["youtube", "wiki", "stack", "simple"]
    losses = measure(models, sets)
    print("\nPERPLEXITY on text none of them trained on (lower = less surprised):")
    print(f"{'':14}" + "".join(f"{s:>10}" for s in sets))
    for m in models:
        print(f"{m:14}" + "".join(f"{perplexity(losses[(m, s)]):>10.0f}" for s in sets))
    print("\nLeast surprised by each kind of text:", cross_table(losses))
    print("\n'Hi, my name is' ...")
    for m in models:
        model, _ = load_model(m)
        print(f"\n[{m}] {generate(model, 'Hi, my name is', n=40, seed=0)}")
