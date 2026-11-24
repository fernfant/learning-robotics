"""Lesson 0: setup. Check Python and PyTorch work, and meet your computer's graphics chip (GPU).

PyTorch is the toolkit almost every AI lab uses. Its main object is a TENSOR: a grid of numbers (a list, a table,
or a stack of tables) that can live on the CPU (the computer's general brain) or the GPU (thousands of tiny
calculators that work at the same time, perfect for the multiplying an LLM does).
  Apple Silicon Macs call their GPU "mps". NVIDIA graphics cards are "cuda". Otherwise we use "cpu".
"""

import time

import torch


# ---------------- YOUR HOMEWORK ----------------

def pick_device():
    """Return "cuda" if torch.cuda.is_available(), else "mps" if torch.backends.mps.is_available(), else "cpu"."""
    # BEGIN SOLUTION
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"
    # END SOLUTION


def times_table(n):
    """A tensor of shape (n, n) where row i, column j holds (i + 1) * (j + 1). times_table(3) ->
        [[1, 2, 3], [2, 4, 6], [3, 6, 9]]
    Hint: r = torch.arange(1, n + 1); then multiply a column by a row: r[:, None] * r[None, :]."""
    # BEGIN SOLUTION
    r = torch.arange(1, n + 1)
    return r[:, None] * r[None, :]
    # END SOLUTION


# ---------------- provided ----------------

def speed(dev, n=2048, reps=20):
    """Multiply two n x n tables reps times; return billions of multiply-adds per second."""
    a, b = torch.randn(n, n, device=dev), torch.randn(n, n, device=dev)
    (a @ b).sum().item()                         # warm up
    t = time.time()
    for _ in range(reps):
        c = a @ b
    c.sum().item()                               # wait for the GPU to really finish
    return 2 * n ** 3 * reps / (time.time() - t) / 1e9


if __name__ == "__main__":
    print(f"PyTorch {torch.__version__}")
    print("A 4 x 4 times table, as a tensor:\n", times_table(4))
    dev = pick_device()
    cpu = speed("cpu")
    print(f"\nCPU: {cpu:,.0f} billion calculations a second")
    if dev != "cpu":
        gpu = speed(dev)
        print(f"GPU ({dev}): {gpu:,.0f} billion a second, {gpu / cpu:.1f} times the CPU")
    else:
        print("No GPU found: everything still works, just slower. Training runs will take longer.")
