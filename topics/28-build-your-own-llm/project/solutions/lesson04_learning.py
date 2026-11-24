"""Lesson 4: learning instead of counting. Your first neural language model, trained by gradient descent.

Lesson 1 counted pairs. Counting can't scale: with 4,096 tokens and a memory of 256 tokens back, there are more
possible histories than atoms in the universe. So instead we LEARN numbers that predict well, by trial and nudge:
  1. a table of numbers (an EMBEDDING): one row per token, one score for every possible next token
  2. guess: look up the row for each token; softmax turns the scores into probabilities
  3. LOSS: the average surprise (-log probability) of the token that really came next (Lesson 1!)
  4. PyTorch's autograd works out the GRADIENT: for every number, which way makes the loss smaller
  5. nudge every number a small step that way (learning rate), and repeat
This model only looks one token back, like Lesson 1. It should end up about as good as counting. The point is
the method: the same 5 steps train GPT-4.
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class Bigram(nn.Module):
    def __init__(self, vocab):
        super().__init__()
        self.table = nn.Embedding(vocab, vocab)      # row = current token, column = score for each next token
        nn.init.zeros_(self.table.weight)              # start knowing nothing: every next token equally likely


# ---------------- YOUR HOMEWORK ----------------

def bigram_loss(model, x, y):
    """x and y are 1-D tensors of token ids of the same length; y[i] is the token that came after x[i].
    scores = model.table(x)  (one row of scores per token); return F.cross_entropy(scores, y).
    cross_entropy does steps 2 and 3 in one go: softmax, then the average -log probability of the right answer."""
    # BEGIN SOLUTION
    return F.cross_entropy(model.table(x), y)
    # END SOLUTION


def descend(model, x, y, lr):
    """One step of gradient descent, by hand:
      1. loss = bigram_loss(model, x, y)
      2. model.zero_grad(); loss.backward()          (autograd fills p.grad for every parameter p)
      3. with torch.no_grad(): for every p in model.parameters(): p -= lr * p.grad
    Return loss.item()."""
    # BEGIN SOLUTION
    loss = bigram_loss(model, x, y)
    model.zero_grad()
    loss.backward()
    with torch.no_grad():
        for p in model.parameters():
            p -= lr * p.grad
    return loss.item()
    # END SOLUTION


# ---------------- provided ----------------

def counting_loss(train, val, vocab, smooth=0.1):
    """Lesson 1's method on tokens: count pairs in train, then measure surprise on val."""
    counts = torch.full((vocab, vocab), smooth)
    counts.index_put_((train[:-1], train[1:]), torch.ones(len(train) - 1), accumulate=True)
    probs = counts / counts.sum(1, keepdim=True)
    return -probs[val[:-1], val[1:]].log().mean().item()


if __name__ == "__main__":
    from lesson03_data import VOCAB, get_tokenizer, tokens
    train, val = tokens("simple")
    train, val = train[:400_000], val[:50_000]
    print(f"Guessing blindly among {VOCAB} tokens: loss ln({VOCAB}) = {math.log(VOCAB):.2f}")
    print(f"Counting pairs (Lesson 1's way):    loss {counting_loss(train, val, VOCAB):.2f} on text it never saw\n")
    torch.manual_seed(0)
    model = Bigram(VOCAB)
    for step in range(601):
        i = torch.randint(len(train) - 1, (8192,))
        loss = descend(model, train[i], train[i + 1], lr=1000.0)     # a huge learning rate: each row only gets a tiny share of the gradient
        if step % 100 == 0:
            with torch.no_grad():
                v = bigram_loss(model, val[:-1], val[1:]).item()
            print(f"   step {step:3}: training loss {loss:.2f}   on unseen text {v:.2f}")
    tok = get_tokenizer()
    the = tok.encode(" the")[0]
    best = model.table.weight[the].topk(5).indices.tolist()
    print(f"\nAfter ' the', the learned table now expects: " + ", ".join(repr(tok.decode([i])) for i in best))
