"""Lesson 6: the Transformer. Stack attention and thinking layers into a real GPT.

A GPT is a tower of identical BLOCKS. Each block does two things, each with a shortcut around it:
    x = x + attention(norm(x))     COMMUNICATE: tokens look at earlier tokens and gather what they need
    x = x + mlp(norm(x))           THINK: each token, on its own, works on what it gathered
The "x + ..." shortcut (a RESIDUAL connection) lets every block add a little to x instead of rewriting it,
which is what lets deep towers train at all. NORM keeps the numbers a sensible size.

The whole model:
    token ids -> token embedding (+ position embedding) -> block, block, ... -> norm -> one score per word in
    the vocabulary for "what comes next?"
This is GPT-2's design, the "vintage car" in the video. Lesson 9 swaps in the modern parts.
"""

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from lesson05_attention import MultiHeadAttention


@dataclass
class Config:
    vocab: int = 4096
    block: int = 256        # context: how many tokens it can see at once
    d: int = 256            # size of each token's vector
    layers: int = 6
    heads: int = 4
    dropout: float = 0.1
    norm: str = "layer"     # Lesson 9: "rms"
    mlp: str = "gelu"       # Lesson 9: "swiglu"
    pos: str = "learned"    # Lesson 9: "rope"


class MLP(nn.Module):
    """The THINK step: widen to 4x, a bend (GELU), back to size. Each token on its own."""

    def __init__(self, c):
        super().__init__()
        self.up, self.down = nn.Linear(c.d, 4 * c.d, bias=False), nn.Linear(4 * c.d, c.d, bias=False)

    def forward(self, x):
        return self.down(F.gelu(self.up(x)))


def make_norm(c):
    if c.norm == "rms":
        from lesson09_modern import RMSNorm
        return RMSNorm(c.d)
    return nn.LayerNorm(c.d)


def make_mlp(c):
    if c.mlp == "swiglu":
        from lesson09_modern import SwiGLU
        return SwiGLU(c.d)
    return MLP(c)


# ---------------- YOUR HOMEWORK ----------------

class Block(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.norm1, self.attn = make_norm(c), MultiHeadAttention(c.d, c.heads)
        self.norm2, self.mlp = make_norm(c), make_mlp(c)
        self.drop = nn.Dropout(c.dropout)

    def forward(self, x):
        """Communicate, then think, each with a shortcut:
            x = x + drop(attn(norm1(x)))
            x = x + drop(mlp(norm2(x)))
        Return x."""
        # BEGIN SOLUTION
        x = x + self.drop(self.attn(self.norm1(x)))
        x = x + self.drop(self.mlp(self.norm2(x)))
        return x
        # END SOLUTION


def count_params(model):
    """How many numbers the model learns: add up p.numel() for every p in model.parameters()."""
    # BEGIN SOLUTION
    return sum(p.numel() for p in model.parameters())
    # END SOLUTION


class GPT(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.c = c
        self.tok = nn.Embedding(c.vocab, c.d)
        self.pos = nn.Embedding(c.block, c.d) if c.pos == "learned" else None
        self.blocks = nn.ModuleList(Block(c) for _ in range(c.layers))
        self.norm = make_norm(c)
        self.head = nn.Linear(c.d, c.vocab, bias=False)
        self.head.weight = self.tok.weight          # the same table reads words in and writes them out (saves numbers)
        if c.pos == "rope":
            from lesson09_modern import Rope
            rope = Rope(c.d // c.heads, c.block)
            for b in self.blocks:
                b.attn.rope = rope
        self.apply(self._init)

    @staticmethod
    def _init(m):
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, std=0.02)

    def forward(self, idx, targets=None):
        """idx: (batch, t) token ids. Returns (logits, loss).
          1. x = tok(idx); if self.pos is not None, add pos(torch.arange(t, device=idx.device))
          2. run x through every block in self.blocks, then self.norm
          3. logits = head(x)                      shape (batch, t, vocab)
          4. loss = None, or if targets is given:
             F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))"""
        # BEGIN SOLUTION
        t = idx.size(1)
        x = self.tok(idx)
        if self.pos is not None:
            x = x + self.pos(torch.arange(t, device=idx.device))
        for b in self.blocks:
            x = b(x)
        logits = self.head(self.norm(x))
        loss = None if targets is None else F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))
        return logits, loss
        # END SOLUTION


if __name__ == "__main__":
    import math
    for name, c in [("tiny (this course)", Config()), ("the video's Anton v2", Config(vocab=50257, block=1024, d=1024, layers=12, heads=16)),
                    ("GPT-2 small", Config(vocab=50257, block=1024, d=768, layers=12, heads=12))]:
        print(f"{name:22} {count_params(GPT(c)) / 1e6:6.1f} million numbers")
    m = GPT(Config())
    x = torch.randint(0, 4096, (2, 16))
    logits, loss = m(x, x)
    print(f"\nAn untrained model on random tokens: loss {loss.item():.2f}. Pure guessing among 4096 tokens would be "
          f"ln(4096) = {math.log(4096):.2f}, so it knows nothing yet. Training (Lesson 7) pushes this down.")
