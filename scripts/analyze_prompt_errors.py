"""Rank validation prompts by response-averaged, then seed-averaged CRPS."""
from __future__ import annotations

import argparse
import html
from pathlib import Path

import numpy as np
import pandas as pd

from lenrank import dist as D
from lenrank.arms_study import per_row_crps
from lenrank.eval_dist import load_run


def analyze(preds_dir: Path, runs: list[str], data_path: Path, cap: float = 2048,
            top_n: int = 20) -> tuple[pd.DataFrame, pd.DataFrame]:
    if not runs or len(set(runs)) != len(runs):
        raise ValueError("runs must be nonempty and unique")
    if cap <= 1 or not np.isfinite(cap) or top_n < 1:
        raise ValueError("cap must be finite and > 1; top_n must be positive")
    source = pd.read_parquet(data_path)
    required = {"conversation_id", "prompt_hash", "prompt", "resp_len", "censored"}
    if not required <= set(source.columns):
        raise ValueError(f"source is missing columns: {sorted(required - set(source.columns))}")
    if source.empty or source[list(required)].isna().any().any() or source["conversation_id"].duplicated().any():
        raise ValueError("source must contain nonmissing values and unique conversation IDs")
    if not np.isfinite(source["resp_len"]).all() or (source["resp_len"] < 0).any():
        raise ValueError("response lengths must be finite and nonnegative")
    if source.groupby("prompt_hash")["prompt"].nunique().ne(1).any():
        raise ValueError("each prompt hash must identify one prompt text")
    source = source.set_index("conversation_id")
    prompt_scores = []
    for name in runs:
        run = load_run(preds_dir, name, "val", None, None, cap)
        if run is None:
            raise FileNotFoundError(preds_dir / name / "val.parquet")
        df = run["df"]
        if run["kind"] != "dist":
            raise ValueError(f"{name}: expected distribution predictions and val_probs.npy")
        if df["conversation_id"].duplicated().any() or set(df["conversation_id"]) != set(source.index):
            raise ValueError(f"{name}: validation IDs differ from source")
        expected = source.loc[df["conversation_id"]]
        for column in ("prompt_hash", "resp_len", "censored"):
            if column not in df or not np.array_equal(df[column].to_numpy(), expected[column].to_numpy()):
                raise ValueError(f"{name}: {column} differs from source")
        probs = run["probs"]
        if (not np.isfinite(probs).all() or (probs < 0).any()
                or not np.allclose(probs.sum(axis=1), 1, atol=1e-5)):
            raise ValueError(f"{name}: invalid probability rows")
        scores = per_row_crps(run, cap)
        if not np.isfinite(scores).all():
            raise ValueError(f"{name}: nonfinite CRPS")
        prompt_scores.append(pd.Series(scores, index=df["prompt_hash"], name=name).groupby(level=0).mean())
    seed_scores = pd.concat(prompt_scores, axis=1)
    ranked = source.groupby("prompt_hash").agg(prompt=("prompt", "first"), n_responses=("resp_len", "size"))
    censored = D.censored_flags(source["resp_len"], cap, source["censored"])
    observed = pd.DataFrame({
        "prompt_hash": source["prompt_hash"].to_numpy(),
        "observed": np.where(censored, cap, np.clip(source["resp_len"].to_numpy(), 1, cap)),
        "cap_hit": censored,
    }).groupby("prompt_hash").agg(
        observed_mean=("observed", "mean"),
        observed_range=("observed", lambda x: x.max() - x.min()),
        cap_hits=("cap_hit", "sum"),
    )
    ranked = ranked.join(observed).join(seed_scores.add_prefix("crps_"))
    ranked["crps_mean"] = seed_scores.mean(axis=1)
    ranked["crps_seed_sd"] = seed_scores.std(axis=1, ddof=1)
    ranked = ranked.reset_index().sort_values(
        ["crps_mean", "prompt_hash"], ascending=[False, True], ignore_index=True)
    ranked.insert(0, "rank", np.arange(1, len(ranked) + 1))
    count = min(top_n, len(ranked))
    summaries = []
    for label, subset in ((f"top_{count}", ranked.iloc[:count]),
                          ("rest", ranked.iloc[count:]), ("all", ranked)):
        summaries.append({
            "group": label, "n_prompts": len(subset), "n_responses": int(subset["n_responses"].sum()),
            "mean_crps": subset["crps_mean"].mean(),
            "average_observed_response_length": subset["observed_mean"].mean(),
            "average_within_prompt_range": subset["observed_range"].mean(),
            "prompts_with_cap_hit": int(subset["cap_hits"].gt(0).sum()),
            "share_prompts_with_cap_hit": subset["cap_hits"].gt(0).mean(),
            "capped_responses": int(subset["cap_hits"].sum()),
            "share_total_crps": (subset["crps_mean"].sum() / ranked["crps_mean"].sum()
                                 if ranked["crps_mean"].sum() > 0 else np.nan),
        })
    return ranked, pd.DataFrame(summaries)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preds_dir", type=Path, required=True)
    parser.add_argument("--runs", nargs="+", default=["dist-1x-s0", "dist-1x-s1", "dist-1x-s2"])
    parser.add_argument("--data_path", type=Path, required=True, help="original validation parquet, including prompt text")
    parser.add_argument("--cap", type=float, default=2048)
    parser.add_argument("--top_n", type=int, default=20)
    parser.add_argument("--out_dir", type=Path, required=True)
    args = parser.parse_args(argv)
    ranked, summary = analyze(args.preds_dir, args.runs, args.data_path, args.cap, args.top_n)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    ranked.to_csv(args.out_dir / "prompt_ranking.csv", index=False)
    summary.to_csv(args.out_dir / "summary.csv", index=False)
    lines = [
        "# Highest-CRPS validation prompts", "",
        "Runs: " + ", ".join(f"`{name}`" for name in args.runs) + ".",
        f"Source: `{args.data_path}`. Cap: {args.cap:g} tokens.",
        "CRPS is averaged over responses within each prompt, then across runs; predictions are not ensembled. "
        "Seed SD is sample SD, not a confidence interval. Observed lengths are capped; "
        "a cap hit means the censoring flag is true OR length >= cap. "
        "Summary averages give each prompt equal weight. No test predictions are read.", "",
        "| Rank | Prompt hash | CRPS mean | Seed SD | Observed mean | Cap hits / responses | Prompt |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for row in ranked.head(args.top_n).itertuples():
        text = html.escape(row.prompt, quote=False)
        for char in ("|", "`", "[", "]", "*", "_", "\\", "~"):
            text = text.replace(char, f"&#{ord(char)};")
        text = text.replace("\r", "").replace("\n", "<br>")
        lines.append(f"| {row.rank} | `{row.prompt_hash}` | {row.crps_mean:.2f} | {row.crps_seed_sd:.2f} "
                     f"| {row.observed_mean:.2f} | {row.cap_hits} / {row.n_responses} | {text} |")
    (args.out_dir / "top_prompts.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(summary.to_string(index=False))
    print(f"Wrote prompt_ranking.csv, summary.csv, top_prompts.md to {args.out_dir}")


if __name__ == "__main__":
    main()
