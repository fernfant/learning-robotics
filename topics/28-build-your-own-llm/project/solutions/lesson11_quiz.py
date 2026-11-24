"""Lesson 11: give it an exam. How do you test a model too small to answer questions?

Ask a small model "What is 2 + 2?" and it rambles. The video's trick, used on real benchmarks for small models:
don't let it write. Instead, for each multiple-choice option, measure HOW LIKELY the model thinks that option is
as the next words, and pick the most likely one.
    "Water freezes at a temperature of"  + " zero degrees"   -> log-probability -6.1   <- most likely: its answer
                                         + " ninety degrees" -> log-probability -9.8
Add up the log-probabilities of the option's tokens (the TOTAL). Long options get more tokens and so lower
totals, which sounds unfair, so you'll also try the AVERAGE per token and see which works better. (On our quiz the
total wins: the average likes long, fluent nonsense such as "a phone call to the moon".)

quiz.json has 40 questions in two kinds, like the video's two benchmarks: "science" (like SciQ) and "everyday"
(common sense, like SWAG). Four options each, so guessing scores 25%. Add your own questions!
"""

import json
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

from lesson03_data import get_tokenizer

QUIZ = Path(__file__).resolve().parent / "quiz.json"


# ---------------- YOUR HOMEWORK ----------------

def option_logprobs(logits, option_ids):
    """logits: (n, vocab) scores the model gave at the n positions just BEFORE each option token.
    option_ids: the n option tokens. Return a list of n floats: log-probability of each option token.
    Hint: lp = F.log_softmax(logits, dim=-1); then lp[i, option_ids[i]] for each i."""
    # BEGIN SOLUTION
    lp = F.log_softmax(logits.float(), dim=-1)
    return [lp[i, t].item() for i, t in enumerate(option_ids)]
    # END SOLUTION


def pick(scores, average=False):
    """scores: one list of token log-probabilities per option. Return the index of the best option, using the
    average per token if average is True, otherwise the total."""
    # BEGIN SOLUTION
    vals = [sum(s) / len(s) if average else sum(s) for s in scores]
    return max(range(len(vals)), key=vals.__getitem__)
    # END SOLUTION


# ---------------- provided ----------------

@torch.no_grad()
def score_options(model, question, options):
    tok = get_tokenizer()
    dev = next(model.parameters()).device
    q = tok.encode(question)
    out = []
    for opt in options:
        o = tok.encode(" " + opt.strip())
        ids = (q + o)[-model.c.block:]
        logits, _ = model(torch.tensor([ids], device=dev))
        n = len(o)
        out.append(option_logprobs(logits[0, -n - 1:-1].cpu(), o))
    return out


def run_quiz(model, average=False, kinds=None):
    """Returns {kind: (right, total)}."""
    res = {}
    for q in json.loads(QUIZ.read_text()):
        if kinds and q["kind"] not in kinds:
            continue
        choice = pick(score_options(model, q["question"], q["options"]), average)
        r, t = res.get(q["kind"], (0, 0))
        res[q["kind"]] = (r + (choice == q["answer"]), t + 1)
    return res


if __name__ == "__main__":
    from lesson07_train import load_model
    from paths import RUNS
    names = sys.argv[1:] or sorted(p.stem for p in RUNS.glob("*.pt") if not p.stem.startswith("tokens_"))
    qs = json.loads(QUIZ.read_text())
    q = qs[0]
    print(f"Example: {q['question']} ... {' / '.join(q['options'])}\n")
    print(f"{'model':16}{'science':>10}{'everyday':>10}{'all':>8}{'all (average)':>15}   (guessing = 25%)")
    for n in names:
        model, _ = load_model(n)
        r, ra = run_quiz(model), run_quiz(model, average=True)
        right, total = sum(v[0] for v in r.values()), sum(v[1] for v in r.values())
        print(f"{n:16}" + "".join(f"{r[k][0] / r[k][1]:>10.0%}" for k in ("science", "everyday")) + f"{right / total:>8.0%}"
              + f"{sum(v[0] for v in ra.values()) / total:>15.0%}")
    print("\n20 questions per kind, so one question is 5%. Differences under about 10% could just be luck.")
