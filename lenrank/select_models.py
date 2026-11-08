"""Print the most frequent answering models in the processed training split.

Used by the run scripts so model names never have to be typed by hand:
    MODELS=$(python -m lenrank.select_models --data_dir data/processed --top_k 6)
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


def top_models(data_dir: Path, top_k: int, skip: int = 0) -> list[str]:
    counts = pd.read_parquet(data_dir / "train.parquet", columns=["model"])["model"].value_counts()
    return counts.index[skip: skip + top_k].tolist()


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data_dir", type=Path, default=Path("data/processed"))
    p.add_argument("--top_k", type=int, default=6)
    p.add_argument("--skip", type=int, default=0, help="skip the first N models (for held-out sets)")
    args = p.parse_args()
    print(" ".join(top_models(args.data_dir, args.top_k, args.skip)))


if __name__ == "__main__":
    main()
