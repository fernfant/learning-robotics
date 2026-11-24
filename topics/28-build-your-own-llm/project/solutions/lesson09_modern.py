"""Lesson 9: from vintage car to Lamborghini. The three upgrades the video made, and whether they help.

GPT-2 (2019) is what you built in Lesson 6. Modern models (Llama, Qwen, DeepSeek) swap three parts:
  RMSNorm   instead of LayerNorm. Only rescales the vector to a standard size; skips centring. Fewer sums, same job.
  SwiGLU    instead of the GELU MLP. Two paths: one is "squashed" with SiLU and used as a GATE (a dimmer switch)
            on the other. Nobody fully knows why it works better ("divine benevolence", says the paper). It does.
  RoPE      instead of learned positions. Rather than ADDING a position vector, it ROTATES each query and key by an
            angle that depends on its position. Then q . k only depends on HOW FAR APART two tokens are, which
            is what usually matters ("the word 2 back"), and copes better with longer text.
Then you measure each one, because "the paper says so" is not evidence. Same number of steps for each, so you
compare how much each one LEARNS per step; the ms-a-step column shows what each one COSTS.

    python lesson09_modern.py          600 steps each (about 12 minutes in all)
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------- YOUR HOMEWORK ----------------

class RMSNorm(nn.Module):
    def __init__(self, d, eps=1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(d))

    def forward(self, x):
        """Divide x by its root-mean-square along the last dimension, then multiply by self.weight:
            rms = sqrt(mean(x ** 2, last dim, keepdim=True) + eps)
            return x / rms * self.weight"""
        # BEGIN SOLUTION
        rms = torch.sqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        return x / rms * self.weight
        # END SOLUTION


class SwiGLU(nn.Module):
    def __init__(self, d):
        super().__init__()
        h = int(8 * d / 3)          # a bit narrower than 4d, so it has about the same number of parameters as the GELU MLP
        self.gate, self.up, self.down = nn.Linear(d, h, bias=False), nn.Linear(d, h, bias=False), nn.Linear(h, d, bias=False)

    def forward(self, x):
        """down( silu(gate(x)) * up(x) ).  F.silu is the "squash"; * multiplies element by element."""
        # BEGIN SOLUTION
        return self.down(F.silu(self.gate(x)) * self.up(x))
        # END SOLUTION


def rotate_pairs(x, cos, sin):
    """Rotate each pair of numbers (x0, x1), (x2, x3), ... in the last dimension by an angle.
    x has shape (..., t, d); cos and sin have shape (t, d // 2): one angle per position and pair.
        a = x[..., 0::2]   (the first of every pair)      b = x[..., 1::2]   (the second)
        new_a = a * cos - b * sin
        new_b = a * sin + b * cos
    Put them back interleaved: torch.stack([new_a, new_b], dim=-1).flatten(-2)."""
    # BEGIN SOLUTION
    a, b = x[..., 0::2], x[..., 1::2]
    return torch.stack([a * cos - b * sin, a * sin + b * cos], dim=-1).flatten(-2)
    # END SOLUTION


# ---------------- provided ----------------

class Rope(nn.Module):
    """Precomputes the angles: pair i turns by position * base^(-2i/d). Low pairs spin fast, high pairs slowly,
    like the hands of a clock, so every position gets a unique pattern."""

    def __init__(self, d, max_t, base=10000):
        super().__init__()
        freqs = base ** (-torch.arange(0, d, 2).float() / d)
        angles = torch.outer(torch.arange(max_t).float(), freqs)
        self.register_buffer("cos", angles.cos(), persistent=False)
        self.register_buffer("sin", angles.sin(), persistent=False)

    def forward(self, x):
        t = x.size(-2)
        return rotate_pairs(x, self.cos[:t], self.sin[:t])


VARIANTS = {
    "GPT-2 style (Lesson 6)": dict(norm="layer", mlp="gelu", pos="learned"),
    "+ RMSNorm": dict(norm="rms", mlp="gelu", pos="learned"),
    "+ RMSNorm + SwiGLU": dict(norm="rms", mlp="swiglu", pos="learned"),
    "+ RMSNorm + SwiGLU + RoPE (modern)": dict(norm="rms", mlp="swiglu", pos="rope"),
}


if __name__ == "__main__":
    import sys
    from lesson07_train import train
    torch.manual_seed(0)
    q = torch.randn(1, 8)
    rope = Rope(8, 64)
    k = torch.randn(1, 8)
    s = [(rope(torch.cat([torch.zeros(p, 8), q]))[-1] @ rope(torch.cat([torch.zeros(p + 3, 8), k]))[-1]).item() for p in (0, 10, 40)]
    print("1) RoPE: a query 3 tokens before a key gives the same score wherever they are in the text:")
    print("   " + "   ".join(f"{v:.4f}" for v in s))
    steps = int(sys.argv[1]) if len(sys.argv) > 1 else 600
    print(f"\n2) THE EXPERIMENT: four models, same data (simple), same {steps} training steps each. Lower val loss = better.")
    results = {}
    for name, v in VARIANTS.items():
        print(f"\n--- {name}")
        results[name] = train("simple", steps=steps, quiet=True, save=False, **v)
    print()
    base = results["GPT-2 style (Lesson 6)"]["val"]
    for name, r in results.items():
        print(f"   {name:38} val loss {r['val']:.3f} ({r['val'] - base:+.3f})   {r['seconds'] / r['steps'] * 1000:4.0f} ms a step")
