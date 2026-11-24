# Build your own LLM, from zero

Over 13 lessons you build a real GPT-style language model from scratch: your own tokenizer, your own attention,
your own Transformer, trained on your own computer. Then you repeat a real experiment (same model, different
reading, different "personality"), give your models an exam, and finish with **your own dedicated model**:
an expert on a topic you choose.

It follows the video "I Trained an LLM on 1.1M YouTube Videos" (Green Code), shrunk to fit a laptop: his models
had about 230 million numbers and cost about $30 each to train on a rented GPU. Yours have about 6 million and
train in 5–10 minutes for free.

## What you need

- A computer with **Python 3.10 or newer** (`python3 --version`). A Mac with Apple Silicon (M1–M4) or a PC with an
  NVIDIA graphics card makes training several times faster; any computer works, just slower.
- About **1 GB of disk** for PyTorch and the training text (more on Linux with an NVIDIA card).
- A grown-up for the first setup (it downloads PyTorch, about 140 MB on a Mac or Windows PC, and about 20 MB of text).

## Setup (once, with a grown-up)

```
cd project
python3 -m venv .venv
source .venv/bin/activate          (Windows: .venv\Scripts\activate)
pip install -r requirements.txt
python make_starters.py            makes your homework/ folder
cd homework
python get_data.py                 downloads about 5 MB each of four kinds of text (a few minutes)
```

Every time you come back: `cd project`, then `source .venv/bin/activate`.

## The folders

```
project/
  homework/      <- YOUR files. Open the lesson file, fill in the TODOs.
  solutions/     <- worked answers. Only peek after you've really tried!
  data/          <- the downloaded text (never shared: it's not ours to republish)
  runs/          <- your tokenizer and trained models
  check.py       <- marks your homework:  python check.py 3
```

## The lessons

| # | File | You build | You'll see |
|---|---|---|---|
| 0 | lesson00_setup.py | your toolkit | how fast your GPU is |
| 1 | lesson01_counting.py | a letter-counting model | it invents new words |
| 2 | lesson02_tokens.py | your own tokenizer (BPE) | text turn into numbers |
| 3 | lesson03_data.py | your dataset | four kinds of text, tokenized |
| 4 | lesson04_learning.py | a model that learns | gradient descent matching counting |
| 5 | lesson05_attention.py | attention | words looking back at words |
| 6 | lesson06_gpt.py | a whole GPT | 5.8 million numbers, untrained |
| 7 | lesson07_train.py | the training loop | loss falling from 8.3 to about 4 |
| 8 | lesson08_generate.py | a text writer | your model talks |
| 9 | lesson09_modern.py | RMSNorm, SwiGLU, RoPE | whether upgrades really help |
| 10 | lesson10_data_matters.py | the video's experiment | YouTube vs Wikipedia vs Stack Exchange |
| 11 | lesson11_quiz.py | an exam for models | scores on science and everyday questions |
| 12 | lesson12_my_model.py | **your dedicated model** | an expert on your topic |

Check any lesson with `python check.py N` from the project folder. All of them: `python check.py all`.

## Where the text comes from

All openly licensed, downloaded by `get_data.py` from Hugging Face: YouTube Commons and Stack Exchange from the
Common Pile (the same collection the video used), English Wikipedia, and Simple English Wikipedia. Lesson 12
downloads Simple English Wikipedia articles on your topic. Wikipedia and Stack Exchange text is CC BY-SA.
