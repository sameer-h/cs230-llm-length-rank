"""Evaluate a saved Gaussian checkpoint on an explicitly selected split."""
from __future__ import annotations

import argparse
from pathlib import Path

from lenrank.predict_parametric import predict_split as _predict_split


def predict_split(run_dir: str | Path, data_dir: str | Path, split: str, device: str = "auto",
                  batch_size: int = 64) -> Path:
    return _predict_split(run_dir, data_dir, split, device, batch_size, expected_loss="gaussian")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run_dir", required=True)
    parser.add_argument("--data_dir", required=True)
    parser.add_argument("--split", required=True, choices=["val", "test"])
    parser.add_argument("--device", default="auto")
    parser.add_argument("--batch_size", type=int, default=64)
    args = parser.parse_args(argv)
    print(predict_split(args.run_dir, args.data_dir, args.split, args.device, args.batch_size))


if __name__ == "__main__":
    main()
