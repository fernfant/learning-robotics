"""Lesson 8: make it talk. Turn the model's scores into words, one token at a time.

The model gives a score (a "logit") for every token in the vocabulary. To write, repeat:
  1. look at the last `block` tokens and get the scores for what comes next
  2. TEMPERATURE: divide the scores by it. Low (0.3) = careful and repetitive; 1 = as trained; high (1.5) = wild.
  3. TOP-K: keep only the k best-scoring tokens, so it never picks something silly from the long tail.
  4. softmax -> probabilities, then roll a weighted dice to pick one token. Add it to the text. Go again.

    python lesson08_generate.py simple "The moon is"
    python lesson08_generate.py simple "Hi, my name is" --temp 0.7
"""

import sys

import torch
import torch.nn.functional as F

from lesson03_data import get_tokenizer


# ---------------- YOUR HOMEWORK ----------------

def sample_next(logits, temperature=1.0, top_k=None, gen=None):
    """logits: a 1-D tensor of scores, one per token. Return the chosen token id (an int).
      - if temperature == 0: return the index of the biggest score (logits.argmax()); no dice
      - otherwise divide logits by temperature
      - if top_k: find the k-th biggest score (torch.topk(logits, k).values[-1]) and set every score below
        it to float("-inf")
      - probs = F.softmax(logits, dim=-1); pick with torch.multinomial(probs, 1, generator=gen)"""
    # BEGIN SOLUTION
    if temperature == 0:
        return int(logits.argmax())
    logits = logits / temperature
    if top_k:
        kth = torch.topk(logits, min(top_k, logits.numel())).values[-1]
        logits = logits.masked_fill(logits < kth, float("-inf"))
    probs = F.softmax(logits, dim=-1)
    return int(torch.multinomial(probs, 1, generator=gen))
    # END SOLUTION


# ---------------- provided ----------------

@torch.no_grad()
def generate(model, prompt, n=60, temperature=0.8, top_k=40, seed=None, stop_at_end=True):
    tok = get_tokenizer()
    dev = next(model.parameters()).device
    gen = torch.Generator().manual_seed(seed) if seed is not None else None
    ids = tok.encode(prompt)
    for _ in range(n):
        x = torch.tensor([ids[-model.c.block:]], device=dev)
        logits, _ = model(x)
        nxt = sample_next(logits[0, -1].float().cpu(), temperature, top_k, gen)
        if nxt == 0 and stop_at_end:           # token 0 marks the end of a document
            break
        ids.append(nxt)
    return tok.decode(ids)


if __name__ == "__main__":
    from lesson07_train import load_model
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    name = args[0] if args else "simple"
    prompt = args[1] if len(args) > 1 else "Hi, my name is"
    temp = float(sys.argv[sys.argv.index("--temp") + 1]) if "--temp" in sys.argv else 0.8
    model, ck = load_model(name)
    print(f"model '{name}' (trained on {', '.join(ck['data'])}, val loss {ck['results']['val']:.2f}), temperature {temp}\n")
    for s in range(3):
        print(f"{s + 1}) {generate(model, prompt, temperature=temp, seed=s)}\n")
