"""Where things live. data/ holds downloaded text; runs/ holds your trained models and tokenizer."""

from pathlib import Path

PROJECT = Path(__file__).resolve().parent.parent
DATA = PROJECT / "data"
RUNS = PROJECT / "runs"
RUNS.mkdir(exist_ok=True)
