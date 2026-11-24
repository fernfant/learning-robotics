"""Check your homework.

    python check.py 3                 check lesson 3
    python check.py all               check every lesson
    python check.py 3 --solutions     check the worked solutions instead (for grown-ups)

Run it from the project folder (the one that contains this file). Each check takes a few seconds; none of
them trains a big model.
"""

import importlib
import math
import random
import sys
from pathlib import Path

GREEN, RED, YELLOW, END = "\033[32m", "\033[31m", "\033[33m", "\033[0m"
HERE = Path(__file__).resolve().parent


class Fail(Exception):
    pass


def expect(cond, hint):
    if not cond:
        raise Fail(hint)


def close(a, b, tol=1e-4):
    return abs(a - b) <= tol


def lesson00(m):
    import torch
    return [
        ("pick_device", lambda: expect(m.pick_device() in ("cuda", "mps", "cpu"), 'pick_device() should return "cuda", "mps" or "cpu"')),
        ("times_table", lambda: [expect(m.times_table(3).tolist() == [[1, 2, 3], [2, 4, 6], [3, 6, 9]], "times_table(3) should be [[1,2,3],[2,4,6],[3,6,9]]"),
                                 expect(tuple(m.times_table(5).shape) == (5, 5), "times_table(5) should be a 5 x 5 tensor")]),
    ]


def lesson01(m):
    c = m.count_pairs(["hi", "ha"])
    return [
        ("count_pairs", lambda: [expect(c["."]["h"] == 2, 'in ["hi", "ha"], "h" starts 2 words: counts["."]["h"] should be 2'),
                                 expect(c["h"]["i"] == 1 and c["h"]["a"] == 1, 'after "h" comes "i" once and "a" once'),
                                 expect(c["i"]["."] == 1, 'remember the "." at the END of each word too')]),
        ("next_probs", lambda: [expect(close(m.next_probs(c, "h")["i"], 0.5), 'after "h": "i" half the time, so 0.5'),
                                expect(close(sum(m.next_probs(c, ".").values()), 1.0), "probabilities must add up to 1")]),
        ("make_word", lambda: [expect(m.make_word(c, random.Random(i)) in ("hi", "ha"), 'with only "hi" and "ha" counted, every invented word must be one of them')
                               for i in range(20)]),
        ("surprise", lambda: [expect(close(m.surprise(c, "hi"), (0 + math.log(2) + 0) / 3), 'surprise(c, "hi"): -log of 1, 0.5 and 1, averaged over 3 pairs'),
                              expect(m.surprise(c, "zz") > 10, "a never-seen pair should count as probability 1e-6: very surprising")]),
    ]


def lesson02(m):
    return [
        ("to_bytes", lambda: [expect(m.to_bytes("Hi") == [72, 105], 'to_bytes("Hi") should be [72, 105]'),
                              expect(len(m.to_bytes("é")) == 2, '"é" is two bytes in UTF-8')]),
        ("pair_counts", lambda: expect(dict(m.pair_counts({(1, 2, 3): 10, (2, 3): 4})) == {(1, 2): 10, (2, 3): 14},
                                       "{(1, 2, 3): 10, (2, 3): 4} should give {(1, 2): 10, (2, 3): 14}")),
        ("merge", lambda: [expect(list(m.merge([1, 2, 3, 1, 2], (1, 2), 9)) == [9, 3, 9], "merge([1, 2, 3, 1, 2], (1, 2), 9) should be [9, 3, 9]"),
                           expect(list(m.merge([5, 5, 5], (5, 5), 7)) == [7, 5], "merges don't overlap: [5, 5, 5] -> [7, 5]")]),
        ("train_bpe", lambda: [expect(len(m.train_bpe("aaab aaab aaab", 260)) >= 2, "train_bpe should return a list of merges"),
                               expect(m.train_bpe("aaab aaab aaab", 260)[0] == ((97, 97), 256), 'the most common pair in "aaab aaab aaab" is (97, 97), "aa": it becomes 256')]),
        ("round trip", lambda: (lambda t: expect(t.decode(t.encode("Hello robot! héllo")) == "Hello robot! héllo",
                                                 "encoding then decoding must give back exactly the same text"))(m.Tokenizer(m.train_bpe("hello robot hello robot", 280)))),
    ]


def lesson03(m):
    return [
        ("clean", lambda: [expect(m.clean("  Hi   there\n\n\n\nbye ") == "Hi there\n\nbye", 'clean("  Hi   there\\n\\n\\n\\nbye ") should be "Hi there\\n\\nbye"')]),
        ("split", lambda: [expect(m.split(list(range(10)), 0.2) == ([0, 1, 2, 3, 4, 5, 6, 7], [8, 9]), "split(range(10), 0.2): the last 2 are val")]),
        ("chars_per_token", lambda: [expect(close(m.chars_per_token("abcdef", [1, 2, 3]), 2.0), "6 characters in 3 tokens is 2.0"),
                                     expect(m.chars_per_token("abc", []) == 0, "no tokens: return 0")]),
    ]


def lesson04(m):
    import torch
    torch.manual_seed(0)
    b = m.Bigram(5)
    x, y = torch.tensor([0, 1, 2]), torch.tensor([1, 2, 3])
    return [
        ("bigram_loss", lambda: expect(close(m.bigram_loss(b, x, y).item(), math.log(5)),
                                       "a fresh model (all zeros) gives every token equal odds: loss should be ln(5) = 1.609")),
        ("descend", lambda: (lambda first: [expect(close(first, math.log(5)), "descend should return the loss BEFORE the step"),
                                            expect(m.descend(b, x, y, 1.0) < first, "after a step, the loss should be smaller")])(m.descend(b, x, y, 1.0))),
    ]


def lesson05(m):
    import torch
    import torch.nn.functional as F
    torch.manual_seed(0)
    q, k, v = torch.randn(2, 6, 8), torch.randn(2, 6, 8), torch.randn(2, 6, 8)
    return [
        ("causal_mask", lambda: expect(m.causal_mask(3).tolist() == [[True, False, False], [True, True, False], [True, True, True]],
                                       "causal_mask(3): each row may see itself and earlier positions only")),
        ("attention", lambda: (lambda out_w: [expect(torch.allclose(out_w[0], F.scaled_dot_product_attention(q, k, v, is_causal=True), atol=1e-5),
                                                     "your attention should match PyTorch's scaled_dot_product_attention(is_causal=True)"),
                                              expect(torch.allclose(out_w[1].sum(-1), torch.ones(2, 6)), "each row of weights must add up to 1"),
                                              expect(out_w[1][0, 0, 1].item() == 0, "the first token must not look at the second (the future)")])(m.attention(q, k, v))),
    ]


def lesson06(m):
    import torch
    c = m.Config(vocab=50, block=16, d=32, layers=2, heads=4, dropout=0.0)
    torch.manual_seed(0)
    g = m.GPT(c)
    x = torch.randint(0, 50, (2, 10))
    return [
        ("count_params", lambda: expect(m.count_params(torch.nn.Linear(3, 2)) == 8, "a Linear(3, 2) has 3*2 weights + 2 biases = 8")),
        ("Block", lambda: expect(m.Block(c)(torch.randn(2, 10, 32)).shape == (2, 10, 32), "a Block keeps the shape: (2, 10, 32) in, (2, 10, 32) out")),
        ("GPT forward", lambda: (lambda out: [expect(out[0].shape == (2, 10, 50), "logits should have shape (batch, t, vocab) = (2, 10, 50)"),
                                              expect(out[1] is not None and abs(out[1].item() - math.log(50)) < 0.5,
                                                     "an untrained model's loss should be close to ln(50) = 3.9")])(g(x, x))),
        ("no peeking", lambda: (lambda a, b: expect(torch.allclose(a[0, :5], b[0, :5], atol=1e-5),
                                                    "changing token 7 must not change the predictions for tokens 0-4 (check the causal mask)"))(
            g(x)[0], g(torch.cat([x[:, :7], (x[:, 7:] + 1) % 50], 1))[0])),
    ]


def lesson07(m):
    import torch
    data = torch.arange(100)
    return [
        ("get_batch", lambda: (lambda xy: [expect(xy[0].shape == (4, 8) and xy[1].shape == (4, 8), "get_batch(data, 8, 4) should give two (4, 8) tensors"),
                                           expect(torch.equal(xy[1], xy[0] + 1), "the target is the input shifted by one token")])(m.get_batch(data, 8, 4, torch.Generator().manual_seed(0)))),
        ("lr_at", lambda: [expect(close(m.lr_at(0, 1000, 1e-3, 100), 1e-5), "warm-up starts small: lr_at(0, ...) = 1e-3 * 1 / 100"),
                           expect(close(m.lr_at(99, 1000, 1e-3, 100), 1e-3), "at the end of warm-up the rate reaches max_lr"),
                           expect(close(m.lr_at(1000, 1000, 1e-3, 100), 1e-4), "at the very end it has cooled to max_lr * 0.1"),
                           expect(m.lr_at(300, 1000) > m.lr_at(700, 1000), "after warm-up it should keep going down")]),
    ]


def lesson08(m):
    import torch
    logits = torch.tensor([1.0, 3.0, 2.0, -1.0])
    return [
        ("temperature 0", lambda: expect(m.sample_next(logits, 0) == 1, "temperature 0 always picks the highest score (index 1)")),
        ("top_k", lambda: expect(all(m.sample_next(logits, 1.0, 2, torch.Generator().manual_seed(i)) in (1, 2) for i in range(30)),
                                 "with top_k=2 only the two best tokens (1 and 2) may ever be picked")),
        ("sampling", lambda: expect(len({m.sample_next(logits, 5.0, None, torch.Generator().manual_seed(i)) for i in range(60)}) >= 3,
                                    "at a high temperature it should sometimes pick other tokens")),
    ]


def lesson09(m):
    import torch
    torch.manual_seed(0)
    x = torch.randn(2, 5, 8)
    return [
        ("RMSNorm", lambda: expect(torch.allclose(m.RMSNorm(8)(x).pow(2).mean(-1), torch.ones(2, 5), atol=1e-3),
                                   "after RMSNorm (weight 1) every vector's mean square should be 1")),
        ("SwiGLU", lambda: expect(m.SwiGLU(8)(x).shape == x.shape, "SwiGLU keeps the shape")),
        ("rotate_pairs", lambda: [expect(torch.allclose(m.rotate_pairs(torch.tensor([[1.0, 0.0]]), torch.tensor([[0.0]]), torch.tensor([[1.0]])),
                                                        torch.tensor([[0.0, 1.0]]), atol=1e-6), "rotating (1, 0) by 90 degrees gives (0, 1)"),
                                  expect(torch.allclose(m.rotate_pairs(x, torch.cos(torch.ones(5, 4)), torch.sin(torch.ones(5, 4))).norm(dim=-1), x.norm(dim=-1), atol=1e-5),
                                         "a rotation never changes a vector's length")]),
    ]


def lesson10(m):
    return [
        ("perplexity", lambda: expect(close(m.perplexity(math.log(10)), 10.0), "perplexity(ln 10) should be 10")),
        ("cross_table", lambda: expect(m.cross_table({("a", "x"): 3.0, ("b", "x"): 2.0, ("a", "y"): 1.0, ("b", "y"): 4.0}) == {"x": "b", "y": "a"},
                                       "for each set, pick the model with the LOWEST loss")),
    ]


def lesson11(m):
    import torch
    logits = torch.log(torch.tensor([[0.5, 0.25, 0.25], [0.1, 0.1, 0.8]]))
    return [
        ("option_logprobs", lambda: expect(all(close(a, b, 1e-4) for a, b in zip(m.option_logprobs(logits, [0, 2]), [math.log(0.5), math.log(0.8)])),
                                           "option tokens 0 then 2: log(0.5) and log(0.8)")),
        ("pick", lambda: [expect(m.pick([[-1.0, -1.0], [-1.5]], average=False) == 1, "by total, -1.5 beats -2.0"),
                          expect(m.pick([[-1.0, -1.0], [-1.5]], average=True) == 0, "by average per token, -1.0 beats -1.5")]),
    ]


def lesson12(m):
    return [
        ("keep_article", lambda: [expect(m.keep_article("word " * 100), "100 words: keep"),
                                  expect(not m.keep_article("word " * 10), "10 words: too short"),
                                  expect(not m.keep_article("List of planets " + "word " * 100), 'a "List of" page: skip')]),
        ("model_card", lambda: (lambda card: [expect("Model: dino" in card and "Topic: dinosaurs" in card, "include the Model: and Topic: lines"),
                                              expect("5.12" in card and "3.40" in card, "round the losses to 2 decimals"),
                                              expect("1,234,567" in card or "1234567" in card, "include the size")])(
            m.model_card("dino", "dinosaurs", 5.1234, 3.4, 1234567, 90))),
    ]


LESSONS = {0: "lesson00_setup", 1: "lesson01_counting", 2: "lesson02_tokens", 3: "lesson03_data", 4: "lesson04_learning",
           5: "lesson05_attention", 6: "lesson06_gpt", 7: "lesson07_train", 8: "lesson08_generate", 9: "lesson09_modern",
           10: "lesson10_data_matters", 11: "lesson11_quiz", 12: "lesson12_my_model"}


def run(n, folder):
    sys.path.insert(0, str(HERE / folder))
    print(f"\nLesson {n} ({LESSONS[n]}.py, {folder}/)")
    try:
        mod = importlib.import_module(LESSONS[n])
        tests = globals()[f"lesson{n:02d}"](mod)
    except NotImplementedError as e:
        print(f"  {YELLOW}not started: {e}{END}")
        return 0, 1
    except Exception as e:
        print(f"  {RED}couldn't load: {type(e).__name__}: {e}{END}")
        return 0, 1
    ok = 0
    for name, test in tests:
        try:
            test()
            print(f"  {GREEN}✓ {name}{END}")
            ok += 1
        except NotImplementedError:
            print(f"  {YELLOW}· {name}: not written yet{END}")
        except Fail as e:
            print(f"  {RED}✗ {name}: {e}{END}")
        except Exception as e:
            print(f"  {RED}✗ {name}: crashed with {type(e).__name__}: {e}{END}")
    return ok, len(tests)


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    folder = "solutions" if "--solutions" in sys.argv else "homework"
    which = list(LESSONS) if not args or args[0] == "all" else [int(args[0])]
    ok = total = 0
    for n in which:
        a, b = run(n, folder)
        ok, total = ok + a, total + b
    colour = GREEN if ok == total else YELLOW
    print(f"\n{colour}{ok} of {total} checks passed{END}")
