"""Lesson 5: attention. How each word gets to look back at the words before it.

The bigram model (Lesson 4) only sees ONE token to guess the next. "The cat sat on the ..." needs more:
it needs to look back at "cat" and "sat". Attention lets every token ask a question about earlier tokens:
  QUERY  q   what am I looking for?          ("I'm 'the', looking for a noun to be about")
  KEY    k   what do I contain?              ("I'm 'cat', a noun")
  VALUE  v   what do I pass on if chosen?
  score = q . k  (a dot product: big when they match), divided by sqrt(size) so numbers stay sensible,
  softmax turns scores into weights that add up to 1, and the output is the weighted mix of values.
CAUSAL MASK: a token may only look BACK, never at the future (that would be cheating: the answer is there).
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------- YOUR HOMEWORK ----------------

def causal_mask(t, device=None):
    """A t x t tensor of True/False: True where position i may look at position j, which is when j <= i.
    causal_mask(3) -> [[T, F, F], [T, T, F], [T, T, T]].  Hint: torch.tril(torch.ones(t, t, device=device)).bool()"""
    # BEGIN SOLUTION
    return torch.tril(torch.ones(t, t, device=device)).bool()
    # END SOLUTION


def attention(q, k, v, causal=True):
    """q, k, v have shape (..., t, d): t tokens, each a vector of size d.
      1. scores = q @ k.transpose(-2, -1) / sqrt(d)          shape (..., t, t)
      2. if causal: set scores where the mask is False to float("-inf")   (scores.masked_fill(~mask, ...))
      3. weights = softmax(scores, dim=-1)
      4. return weights @ v, weights"""
    # BEGIN SOLUTION
    t, d = q.shape[-2], q.shape[-1]
    scores = q @ k.transpose(-2, -1) / math.sqrt(d)
    if causal:
        scores = scores.masked_fill(~causal_mask(t, q.device), float("-inf"))
    weights = F.softmax(scores, dim=-1)
    return weights @ v, weights
    # END SOLUTION


# ---------------- provided ----------------

class MultiHeadAttention(nn.Module):
    """Several attention "heads" side by side, each looking for something different, then mixed back together.
    fast=True uses PyTorch's built-in fused version (FlashAttention-style): same maths, much less memory."""

    def __init__(self, d, heads, fast=True):
        super().__init__()
        self.heads, self.fast = heads, fast
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.out = nn.Linear(d, d, bias=False)
        self.rope = None                     # Lesson 9 plugs rotary positions in here

    def forward(self, x):
        b, t, d = x.shape
        q, k, v = self.qkv(x).split(d, dim=2)
        q, k, v = (z.view(b, t, self.heads, d // self.heads).transpose(1, 2) for z in (q, k, v))
        if self.rope is not None:
            q, k = self.rope(q), self.rope(k)
        if self.fast:
            y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        else:
            y, _ = attention(q, k, v)
        return self.out(y.transpose(1, 2).contiguous().view(b, t, d))


if __name__ == "__main__":
    torch.manual_seed(0)
    words = ["the", "cat", "sat", "on", "the", "mat"]
    print("1) THE CAUSAL MASK for 6 words (1 = may look):")
    for w, row in zip(words, causal_mask(6).int().tolist()):
        print(f"   {w:>4} {row}")
    x = torch.randn(6, 8)
    out, w = attention(x, x, x)
    print("\n2) ATTENTION WEIGHTS (random vectors; each row adds to 1; nothing looks ahead):")
    for word, row in zip(words, w.tolist()):
        print(f"   {word:>4} " + " ".join(f"{p:4.2f}" for p in row))
    mine, _ = attention(x[None], x[None], x[None])
    ref = F.scaled_dot_product_attention(x[None], x[None], x[None], is_causal=True)
    print(f"\n3) Yours vs PyTorch's built-in: biggest difference {(mine - ref).abs().max().item():.1e} (tiny = the same)")
