"""Inference for Gaussian and log-normal checkpoints, including capped variants."""
from lenrank.predict_gaussian import main, predict_split

__all__ = ["main", "predict_split"]

if __name__ == "__main__":
    main()
