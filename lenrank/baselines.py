"""Non-neural reference predictors, fit separately for each answering model.

Example:
    python -m lenrank.baselines --data_dir data/processed --models vicuna-13b koala-13b \
        --methods prompt_len_lr tfidf_ridge random oracle --out_dir results/preds

Each method writes <out_dir>/<method><name_suffix>/{val,test}.parquet and meta.json in the
same predictions schema as lenrank.train (higher score = longer predicted response).

- prompt_len_lr: ordinary least squares of log(1 + resp_len) on log(1 + prompt_len); the
  "longer prompt, longer answer" heuristic.
- tfidf_ridge: TF-IDF word 1-2 grams (sublinear tf) + ridge regression on log(1 + resp_len),
  a strong bag-of-words baseline for text regression.
- random: uniform random scores (seeded); a ranking lower bound (tau ~ 0, weighted acc ~ 0.5).
- oracle: score = true resp_len; the shortest-job-first upper bound.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd

from lenrank.data.dataset import load_split, subsample_positions

METHODS = ("prompt_len_lr", "tfidf_ridge", "random", "oracle")
PRED_COLUMNS = ["conversation_id", "model", "prompt_len", "resp_len", "score"]


def _target(df: pd.DataFrame) -> np.ndarray:
    return np.log1p(df["resp_len"].to_numpy(dtype=np.float64))


def _log_prompt_len(df: pd.DataFrame) -> np.ndarray:
    return np.log1p(df["prompt_len"].to_numpy(dtype=np.float64))[:, None]


def fit_predict(
    method: str,
    train: pd.DataFrame,
    evals: dict[str, pd.DataFrame],
    seed: int | Sequence[int] = 0,
    tfidf_max_features: int = 200_000,
    ridge_alpha: float = 1.0,
) -> dict[str, np.ndarray]:
    """Fit `method` on one model's training rows and score each eval frame (float64)."""
    if method == "oracle":
        return {k: d["resp_len"].to_numpy(dtype=np.float64) for k, d in evals.items()}
    if method == "random":
        out = {}
        for j, (k, d) in enumerate(sorted(evals.items())):
            out[k] = np.random.default_rng([*np.atleast_1d(seed).tolist(), j]).random(len(d))
        return out
    if method == "prompt_len_lr":
        from sklearn.linear_model import LinearRegression

        reg = LinearRegression().fit(_log_prompt_len(train), _target(train))
        return {k: reg.predict(_log_prompt_len(d)).astype(np.float64) for k, d in evals.items()}
    if method == "tfidf_ridge":
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.linear_model import Ridge

        vec = TfidfVectorizer(ngram_range=(1, 2), max_features=tfidf_max_features, sublinear_tf=True, dtype=np.float32)
        X = vec.fit_transform(train["prompt"].astype(str))
        reg = Ridge(alpha=ridge_alpha).fit(X, _target(train))
        return {k: reg.predict(vec.transform(d["prompt"].astype(str))).astype(np.float64) for k, d in evals.items()}
    raise ValueError(f"unknown method {method!r}; choose from {METHODS}")


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data_dir", default="data/processed")
    p.add_argument("--models", nargs="+", default=None, help="default: all models in train")
    p.add_argument("--methods", nargs="+", default=list(METHODS), choices=METHODS)
    p.add_argument("--out_dir", default="results/preds")
    p.add_argument("--name_suffix", default="", help="appended to each method's run directory name")
    p.add_argument("--max_train", type=int, default=None, help="cap on training rows PER MODEL (seeded)")
    p.add_argument("--seed", type=int, default=0, help="seed for the random baseline")
    p.add_argument("--data_seed", type=int, default=0, help="row subsampling; matches lenrank.train")
    p.add_argument("--tfidf_max_features", type=int, default=200_000)
    p.add_argument("--ridge_alpha", type=float, default=1.0)
    return p.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> dict[str, dict]:
    args = parse_args(argv)
    train_all = load_split(args.data_dir, "train")
    models = list(args.models) if args.models else sorted(train_all["model"].unique())
    splits = {"val": load_split(args.data_dir, "val", models), "test": load_split(args.data_dir, "test", models)}

    from lenrank.train import _within_model_metrics

    results: dict[str, dict] = {}
    for method in args.methods:
        t0 = time.perf_counter()
        scores = {k: np.full(len(d), np.nan) for k, d in splits.items()}
        n_train = {}
        for model_idx, model in enumerate(models):
            tr = train_all[train_all["model"] == model].reset_index(drop=True)
            if len(tr) == 0:
                raise SystemExit(f"[baselines] model {model!r} has no training rows")
            tr = tr.iloc[subsample_positions(tr["model"], args.max_train, args.data_seed)]
            n_train[model] = int(len(tr))
            masks = {k: (d["model"] == model).to_numpy() for k, d in splits.items()}
            preds = fit_predict(
                method, tr, {k: splits[k][masks[k]] for k in splits}, seed=(args.seed, model_idx),
                tfidf_max_features=args.tfidf_max_features, ridge_alpha=args.ridge_alpha,
            )
            for k in splits:
                scores[k][masks[k]] = preds[k]
        elapsed = time.perf_counter() - t0

        run_dir = Path(args.out_dir).expanduser() / f"{method}{args.name_suffix}"
        run_dir.mkdir(parents=True, exist_ok=True)
        metrics = {}
        for k, d in splits.items():
            out = d[PRED_COLUMNS[:-1]].copy()
            out["score"] = scores[k].astype(np.float64)
            out.to_parquet(run_dir / f"{k}.parquet", index=False)
            metrics[k] = _within_model_metrics(d["resp_len"].to_numpy(), scores[k], d["model"].to_numpy())
        meta = {
            "method": method,
            "run_name": run_dir.name,
            "loss": None,
            "models": models,
            "args": vars(args),
            "train_time_s": round(elapsed, 3),
            "device": "cpu",
            "fit": "separately per answering model on its training rows",
            "n_train_per_model": n_train,
            "n_val": int(len(splits["val"])),
            "n_test": int(len(splits["test"])),
            "val_metrics": metrics["val"],
            "test_metrics": metrics["test"],
            "metric_aggregation": "within-model metrics, count-weighted mean over models",
        }
        with open(run_dir / "meta.json", "w") as f:
            json.dump(meta, f, indent=2, default=str)
        results[method] = meta
        print(f"[baselines] {method:14s} val tau_b={metrics['val']['kendall_tau_b']:+.4f} "
              f"wacc={metrics['val']['weighted_pairwise_acc']:.4f} | test tau_b={metrics['test']['kendall_tau_b']:+.4f} "
              f"wacc={metrics['test']['weighted_pairwise_acc']:.4f} ({elapsed:.1f}s) -> {run_dir}")
    return results


if __name__ == "__main__":
    main()
