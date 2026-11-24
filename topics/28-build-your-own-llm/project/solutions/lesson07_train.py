"""Lesson 7: training for real. Feed it text, measure the mistake, nudge every number, repeat thousands of times.

One training STEP:
  1. take a BATCH: a few random windows of text, each block tokens long. The targets are the same windows
     shifted by one token: for every position, "what came next?"
  2. forward: the model guesses; the loss says how wrong (Lesson 4's surprise, averaged)
  3. backward: PyTorch works out, for every number in the model, which way makes the loss smaller
  4. the optimiser (AdamW) nudges every number a little that way. HOW MUCH is the learning rate.
The learning rate starts at zero, WARMS UP (big early nudges in random directions break things), then slowly
COOLS DOWN (small nudges at the end polish). Every so often we check the loss on text it never trains on.

    python lesson07_train.py simple             train on Simple Wikipedia for 10 minutes
    python lesson07_train.py youtube 5          train on YouTube transcripts for 5 minutes
    python lesson07_train.py all 15             train on all four sets mixed, for 15 minutes
"""

import math
import sys
import time

import torch

from lesson03_data import tokens
from lesson06_gpt import GPT, Config, count_params
from paths import RUNS


# ---------------- YOUR HOMEWORK ----------------

def get_batch(data, block, batch, gen=None):
    """Pick `batch` random starting points i in data (0 <= i <= len(data) - block - 1). For each, the input is
    data[i : i + block] and the target is data[i + 1 : i + block + 1]. Stack them into two (batch, block) tensors.
    Hint: starts = torch.randint(len(data) - block - 1, (batch,), generator=gen)
          x = torch.stack([data[i:i + block] for i in starts])"""
    # BEGIN SOLUTION
    starts = torch.randint(len(data) - block - 1, (batch,), generator=gen)
    x = torch.stack([data[i:i + block] for i in starts])
    y = torch.stack([data[i + 1:i + block + 1] for i in starts])
    return x, y
    # END SOLUTION


def lr_at(step, total, max_lr=1e-3, warmup=100, min_ratio=0.1):
    """The learning rate at this step:
      - warm-up: for step < warmup, rise in a straight line: max_lr * (step + 1) / warmup
      - then a cosine cool-down from max_lr to max_lr * min_ratio at step == total:
          progress = (step - warmup) / max(1, total - warmup)       (clip it to at most 1)
          return min_lr + 0.5 * (max_lr - min_lr) * (1 + cos(pi * progress))"""
    # BEGIN SOLUTION
    if step < warmup:
        return max_lr * (step + 1) / warmup
    min_lr = max_lr * min_ratio
    progress = min(1.0, (step - warmup) / max(1, total - warmup))
    return min_lr + 0.5 * (max_lr - min_lr) * (1 + math.cos(math.pi * progress))
    # END SOLUTION


# ---------------- provided ----------------

def device():
    from lesson00_setup import pick_device
    return pick_device()


@torch.no_grad()
def estimate_loss(model, data, block, batch=32, iters=20, dev="cpu"):
    """Average loss over a few random batches. A fixed seed means every model is tested on the SAME windows."""
    model.eval()
    gen = torch.Generator().manual_seed(1234)
    losses = []
    for _ in range(iters):
        x, y = get_batch(data, block, batch, gen)
        losses.append(model(x.to(dev), y.to(dev))[1].item())
    model.train()
    return sum(losses) / len(losses)


def load_data(sets):
    """sets: one name ("simple"), or a dict of name -> share of the batches ({"simple": 0.7, "mine": 0.3})."""
    sets = {sets: 1.0} if isinstance(sets, str) else sets
    data = {n: tokens(n) for n in sets}
    return sets, data


def train(sets="simple", minutes=10, steps=None, batch=32, lr=1e-3, name=None, init=None, quiet=False, save=True,
          seed=0, **cfg):
    """Train for `minutes` (or a fixed number of `steps`). Returns a dict of results; saves runs/<name>.pt.
    init: the name of a saved model to start from instead of random numbers (fine-tuning, Lesson 12)."""
    torch.manual_seed(seed)
    dev = device()
    shares, data = load_data(sets)
    if init:
        ck = torch.load(RUNS / f"{init}.pt", map_location="cpu")
        c = Config(**ck["config"])
        model = GPT(c)
        model.load_state_dict(ck["model"])
    else:
        c = Config(**cfg)
        model = GPT(c)
    model.to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.1, betas=(0.9, 0.95))
    names = list(shares)
    weights = torch.tensor([shares[n] for n in names], dtype=torch.float)
    gen = torch.Generator().manual_seed(seed)
    # a time budget becomes a step budget after a quick speed test, so the cool-down ends on time
    total = steps or 10**9
    if not quiet:
        print(f"model: {count_params(model) / 1e6:.1f} million numbers · data: {', '.join(names)} · device: {dev}")
    t0, seen, log, step = time.time(), 0, [], 0
    while step < total:
        if steps is None and step == 20:
            per_step = (time.time() - t0) / 20
            total = max(40, int(minutes * 60 / per_step))
            if not quiet:
                print(f"about {per_step * 1000:.0f} ms a step, so {total} steps in {minutes:g} minutes")
        for g in opt.param_groups:
            g["lr"] = lr_at(step, total, lr, warmup=min(100, total // 10))
        src = names[torch.multinomial(weights, 1, generator=gen).item()]
        x, y = get_batch(data[src][0], c.block, batch, gen)
        _, loss = model(x.to(dev), y.to(dev))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        seen += x.numel()
        step += 1
        if step % max(1, total // 10) == 0 or step == total:
            val = sum(shares[n] * estimate_loss(model, data[n][1], c.block, dev=dev) for n in names)
            log.append((step, loss.item(), val))
            if not quiet:
                print(f"step {step:5}/{total}  train loss {loss.item():.3f}  val loss {val:.3f}  "
                      f"({time.time() - t0:.0f} s, {seen / (time.time() - t0):,.0f} tokens/s)")
    secs = time.time() - t0
    val = log[-1][2]
    res = {"val": val, "train": log[-1][1], "steps": step, "tokens": seen, "seconds": secs, "tokens_per_s": seen / secs,
           "params": count_params(model), "log": log}
    if quiet:
        print(f"   {step} steps, {seen / 1e6:.1f}M tokens in {secs / 60:.1f} min: val loss {val:.3f}")
    if save:
        name = name or (sets if isinstance(sets, str) else "mix")
        torch.save({"model": model.state_dict(), "config": vars(c), "data": shares, "results": res}, RUNS / f"{name}.pt")
        if not quiet:
            print(f"saved runs/{name}.pt")
    return res


def load_model(name, dev=None):
    dev = dev or device()
    ck = torch.load(RUNS / f"{name}.pt", map_location="cpu")
    model = GPT(Config(**ck["config"]))
    model.load_state_dict(ck["model"])
    return model.to(dev).eval(), ck


if __name__ == "__main__":
    args = sys.argv[1:]
    sets = args[0] if args else "simple"
    if sets == "all":
        sets = {"youtube": 0.25, "wiki": 0.25, "stack": 0.25, "simple": 0.25}
    minutes = float(args[1]) if len(args) > 1 else 10
    train(sets, minutes=minutes)
