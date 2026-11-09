"""Turn the generated Qwen responses into the three equal-budget training arms.

Each arm is a directory of train/val/test parquet files in the processed-split schema
(see the README's data schema) plus `censored` and `sample_idx`, so `lenrank.train --data_dir <arm>` reads it
like the LMSYS logs:

    conversation_id  f"{prompt_hash}-{sample_idx}"
    model            'qwen2.5-1.5b-instruct'
    prompt           raw prompt text from the processed split
    prompt_hash      as in the processed split
    prompt_len       Qwen tokens of the raw prompt (no chat template)
    resp_len         generated tokens (see lenrank.gen.generate)
    censored         the response hit the generation cap
    sample_idx       which of the prompt's samples this row is

    arm_1x   train: ranks < 40,000, sample 0            (train_l1)
    arm_4x   train: ranks < 10,000, samples 0..3        (train_l1 + train_l4)
    arm_20x  train: ranks < 2,000, samples 0..19        (train_l1 + train_l4 + train_l20)
    all arms val: the val stage (1,000 prompts x 4), test: the test stage (1,000 prompts x 20)

All three arms spend 40,000 generations on training. Partial data is fine: an arm keeps the
prompts whose samples are all present, a split is written once its stage has any chunk, and
arms_summary.json records which arms are complete. Stage sizes come from each stage's
stage.json, so runs made with --size_scale are judged against their scaled design.

CLI:
    python -m lenrank.gen.make_arms --gen_dir data/qwen_gen --data_dir data/processed --out_dir data/qwen
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from lenrank.gen import (
    ARMS, MODEL_TAG, STAGE_ORDER, STAGES, TRAIN_STAGES, chunk_paths, prompt_table, read_stage, read_stage_config,
)

ARM_COLUMNS = ["conversation_id", "model", "prompt", "prompt_hash", "prompt_len", "resp_len", "censored", "sample_idx"]
READ_COLUMNS = ["prompt_hash", "split", "stage", "rank", "sample_idx", "prompt_len_qwen", "resp_len", "censored"]


def stage_targets(gen_dir: str | Path) -> dict[str, dict]:
    """Per stage: target prompt count (from stage.json, else the design) and the design count."""
    out = {}
    for name in STAGE_ORDER:
        cfg = read_stage_config(gen_dir, name) or {}
        design = STAGES[name].n_prompts
        out[name] = {"n_prompts": int(cfg.get("n_prompts", design)), "design_n_prompts": design}
    return out


def load_rows(gen_dir: str | Path, stages: tuple[str, ...]) -> pd.DataFrame | None:
    """Rows of the given stages (response text not loaded); None when none exist."""
    frames = [f for f in (read_stage(gen_dir, s, columns=READ_COLUMNS) for s in stages) if f is not None]
    if not frames:
        return None
    df = pd.concat(frames, ignore_index=True)
    dup = df.duplicated(["prompt_hash", "sample_idx"])
    if dup.any():
        raise SystemExit(f"[arms] {int(dup.sum())} duplicate (prompt_hash, sample_idx) rows in {gen_dir}; "
                         "the generation output is inconsistent")
    return df


def full_prompts(rows: pd.DataFrame, n_prompts: int, k: int) -> pd.DataFrame:
    """Rows of prompts with rank < n_prompts that have all samples 0..k-1 (and only those samples)."""
    sub = rows[(rows["rank"] < n_prompts) & (rows["sample_idx"] < k)]
    counts = sub.groupby("prompt_hash")["sample_idx"].nunique()
    keep = counts.index[counts.to_numpy() == k]
    return sub[sub["prompt_hash"].isin(keep)]


def to_arm_schema(rows: pd.DataFrame, prompts: pd.Series) -> pd.DataFrame:
    """Processed-split schema, ordered by (rank, sample_idx)."""
    rows = rows.sort_values(["rank", "sample_idx"], kind="mergesort")
    text = prompts.reindex(rows["prompt_hash"].to_numpy())
    if text.isna().any():
        missing = int(text.isna().sum())
        raise SystemExit(f"[arms] {missing} generated prompts are missing from the processed split; "
                         "was --data_dir changed after generation?")
    sample = rows["sample_idx"].to_numpy().astype(np.int32)
    out = pd.DataFrame({
        "conversation_id": rows["prompt_hash"].astype(str).to_numpy() + "-" + sample.astype(str),
        "model": MODEL_TAG,
        "prompt": text.to_numpy(),
        "prompt_hash": rows["prompt_hash"].to_numpy(),
        "prompt_len": rows["prompt_len_qwen"].to_numpy().astype(np.int32),
        "resp_len": rows["resp_len"].to_numpy().astype(np.int32),
        "censored": rows["censored"].to_numpy().astype(bool),
        "sample_idx": sample,
    })
    return out[ARM_COLUMNS].reset_index(drop=True)


def _split_info(df: pd.DataFrame, target_prompts: int, samples: int, design_prompts: int) -> dict:
    n_prompts = int(df["prompt_hash"].nunique())
    return {
        "n_prompts": n_prompts, "n_rows": int(len(df)), "samples_per_prompt": samples,
        "target_prompts": target_prompts, "design_prompts": design_prompts,
        "complete": n_prompts == target_prompts and len(df) == target_prompts * samples,
        "censored_share": float(df["censored"].mean()) if len(df) else None,
    }


def make_arms(gen_dir: str | Path, data_dir: str | Path, out_dir: str | Path, verbose: bool = True) -> dict:
    gen_dir, out = Path(gen_dir), Path(out_dir)
    targets = stage_targets(gen_dir)
    train_rows = load_rows(gen_dir, TRAIN_STAGES)
    eval_rows = {"val": load_rows(gen_dir, ("val",)), "test": load_rows(gen_dir, ("test",))}
    stages_found = [s for s in STAGE_ORDER if chunk_paths(gen_dir, s)]
    if train_rows is None and all(v is None for v in eval_rows.values()):
        raise SystemExit(f"[arms] no generated chunks under {gen_dir}")

    texts = {}
    for split in ("train", "val", "test"):
        needed = train_rows is not None if split == "train" else eval_rows[split] is not None
        if needed:
            texts[split] = prompt_table(data_dir, split).set_index("prompt_hash")["prompt"]

    eval_frames, eval_info = {}, {}
    for split, stage in (("val", "val"), ("test", "test")):
        rows = eval_rows[split]
        if rows is None:
            continue
        frame = to_arm_schema(full_prompts(rows, targets[stage]["n_prompts"], STAGES[stage].sample_end), texts[split])
        eval_frames[split] = frame
        eval_info[split] = _split_info(frame, targets[stage]["n_prompts"], STAGES[stage].sample_end,
                                       targets[stage]["design_n_prompts"])

    summary = {"gen_dir": str(gen_dir), "data_dir": str(data_dir), "out_dir": str(out),
               "stages_found": stages_found, "arms": {}}
    for arm, (stage, k) in ARMS.items():
        needed = TRAIN_STAGES[: TRAIN_STAGES.index(stage) + 1]
        missing = [s for s in needed if s not in stages_found]
        if train_rows is None or missing:
            summary["arms"][arm] = {"written": False, "complete": False, "missing_stages": missing}
            continue
        n_target = targets[stage]["n_prompts"]
        train = to_arm_schema(full_prompts(train_rows, n_target, k), texts["train"])
        info = {"train": _split_info(train, n_target, k, targets[stage]["design_n_prompts"]), **eval_info}
        arm_dir = out / arm
        arm_dir.mkdir(parents=True, exist_ok=True)
        train.to_parquet(arm_dir / "train.parquet", index=False)
        for split, frame in eval_frames.items():
            frame.to_parquet(arm_dir / f"{split}.parquet", index=False)
        complete = all(info.get(s, {}).get("complete", False) for s in ("train", "val", "test"))
        full = all(info[s]["target_prompts"] == info[s]["design_prompts"] for s in info)
        summary["arms"][arm] = {"written": True, "complete": complete, "full_design": full,
                                "missing_splits": [s for s in ("val", "test") if s not in eval_frames], **info}
    out.mkdir(parents=True, exist_ok=True)
    (out / "arms_summary.json").write_text(json.dumps(summary, indent=2))
    if verbose:
        _print_summary(summary)
    return summary


def _print_summary(summary: dict) -> None:
    print(f"[arms] stages found: {', '.join(summary['stages_found']) or 'none'}")
    for arm, info in summary["arms"].items():
        if not info["written"]:
            print(f"[arms] {arm}: not written (missing stages: {', '.join(info['missing_stages']) or 'train'})")
            continue
        parts = []
        for split in ("train", "val", "test"):
            s = info.get(split)
            parts.append(f"{split} missing" if s is None else
                         f"{split} {s['n_prompts']:,}/{s['target_prompts']:,} prompts x {s['samples_per_prompt']} = {s['n_rows']:,} rows")
        status = "complete" if info["complete"] else "INCOMPLETE"
        if info["complete"] and not info["full_design"]:
            status += " (scaled design)"
        print(f"[arms] {arm}: {status}; " + "; ".join(parts))
    print(f"[arms] wrote {summary['out_dir']} (summary in arms_summary.json)")


def main(argv: list[str] | None = None) -> dict:
    p = argparse.ArgumentParser(description="Build arm_1x / arm_4x / arm_20x from generated responses.")
    p.add_argument("--gen_dir", default="data/qwen_gen")
    p.add_argument("--data_dir", default="data/processed", help="processed LMSYS splits (for prompt text)")
    p.add_argument("--out_dir", default="data/qwen")
    args = p.parse_args(argv)
    return make_arms(args.gen_dir, args.data_dir, args.out_dir)


if __name__ == "__main__":
    main()
