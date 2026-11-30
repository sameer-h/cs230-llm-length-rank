"""Strict preparation and cap-hit reporting for generated Qwen experiment arms."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pandas as pd

from lenrank.gen import (ARMS, STAGES, STAGE_ORDER, TRAIN_STAGES, chunk_paths, read_stage, read_stage_config,
                         stage_target)
from lenrank.gen.make_arms import make_arms


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def cap_counts(rows: pd.DataFrame, cap: int) -> dict:
    hit = rows["resp_len"] >= cap
    by_length = rows["finish_reason"] == "length"
    censored = rows["censored"].astype(bool)
    if not ((hit | by_length) == censored).all():
        raise ValueError("censor flags disagree with finish reason and generation cap")
    n = len(rows)
    return {"responses": n, "token_limit_hits": int(hit.sum()),
            "token_limit_hit_pct": float(100 * hit.mean()) if n else 0.0,
            "finish_reason_length": int(by_length.sum()), "censored": int(censored.sum()),
            "censored_below_cap": int((censored & ~hit).sum())}


def prepare(gen_dir: str | Path, data_dir: str | Path, out_dir: str | Path, cap: int = 2048,
            train_scale: float = 1.0, eval_scale: float = 1.0) -> dict:
    """Build complete arms; fail before publishing incomplete data.

    train_scale and eval_scale are the --size_scale the training stages and the validation and
    test stages were generated with (1.0 is the proposal's design; 4.0 for training gives the
    160,000-generation arms).
    """
    gen_dir, data_dir, out = Path(gen_dir), Path(data_dir), Path(out_dir)
    if out.exists():
        raise FileExistsError(f"refusing to overwrite {out}")
    columns = ["prompt_hash", "rank", "sample_idx", "resp_len", "finish_reason", "censored"]
    stages, inputs, counts = {}, {}, {}
    for name in STAGE_ORDER:
        stage = STAGES[name]
        cfg = read_stage_config(gen_dir, name)
        if cfg is None or cfg.get("settings", {}).get("max_tokens") != cap:
            raise ValueError(f"{name}: missing or inconsistent max_tokens")
        scale = float(train_scale if name in TRAIN_STAGES else eval_scale)
        n_prompts = stage_target(stage, scale)
        if cfg.get("n_prompts") != n_prompts or cfg.get("settings", {}).get("size_scale") != scale:
            raise ValueError(f"{name}: expected the complete design at scale {scale:g}")
        paths = chunk_paths(gen_dir, name)
        rows = read_stage(gen_dir, name, columns)
        if rows is None or len(rows) != n_prompts * stage.n_samples or rows.duplicated(["prompt_hash", "sample_idx"]).any():
            raise ValueError(f"{name}: missing or duplicate generated responses")
        if not rows["rank"].between(0, n_prompts - 1).all() or not rows["sample_idx"].between(stage.sample_start, stage.sample_end - 1).all():
            raise ValueError(f"{name}: rank or sample index out of bounds")
        if rows.groupby("rank")["prompt_hash"].nunique().ne(1).any() or rows.groupby("prompt_hash")["rank"].nunique().ne(1).any():
            raise ValueError(f"{name}: inconsistent prompt rank mapping")
        if rows["rank"].nunique() != n_prompts or rows.groupby("rank")["sample_idx"].nunique().ne(stage.n_samples).any():
            raise ValueError(f"{name}: incomplete rank/sample coverage")
        if rows["resp_len"].isna().any() or (rows["resp_len"] < 0).any() or rows["finish_reason"].isna().any():
            raise ValueError(f"{name}: invalid response metadata")
        counts[name] = cap_counts(rows, cap)
        stages[name] = rows
        inputs[name] = {str(p.relative_to(gen_dir)): _sha256(p) for p in [gen_dir / name / "stage.json", *paths]}
        print(f"[prepare] {name}: {counts[name]}", flush=True)

    rank_maps = [stages[s][["rank", "prompt_hash"]].drop_duplicates().set_index("rank")["prompt_hash"]
                 for s in TRAIN_STAGES]
    for left, right in zip(rank_maps, rank_maps[1:]):
        if not left.reindex(right.index).equals(right):
            raise ValueError("training stages have inconsistent nested prompt ranks")
    train_hashes = set(stages["train_l1"]["prompt_hash"])
    val_hashes = set(stages["val"]["prompt_hash"])
    test_hashes = set(stages["test"]["prompt_hash"])
    if train_hashes & val_hashes or train_hashes & test_hashes or val_hashes & test_hashes:
        raise ValueError("prompt hashes overlap between train, validation and test")

    summary = make_arms(gen_dir, data_dir, out)
    scaled = train_scale != 1.0 or eval_scale != 1.0
    if not all(summary["arms"][arm]["complete"] and (scaled or summary["arms"][arm]["full_design"]) for arm in ARMS):
        raise ValueError("arm builder did not produce the complete design")
    source = {"train": pd.concat([stages[s] for s in TRAIN_STAGES], ignore_index=True),
              "val": stages["val"], "test": stages["test"]}
    arm_counts = {}
    outputs = {}
    for arm in ARMS:
        arm_counts[arm] = {}
        outputs[arm] = {}
        for split in ("train", "val", "test"):
            path = out / arm / f"{split}.parquet"
            frame = pd.read_parquet(path)
            if frame.duplicated(["prompt_hash", "sample_idx"]).any():
                raise ValueError(f"{arm}/{split}: duplicate responses")
            joined = frame[["prompt_hash", "sample_idx"]].merge(
                source[split][["prompt_hash", "sample_idx", "resp_len", "finish_reason", "censored"]],
                on=["prompt_hash", "sample_idx"], how="left", validate="one_to_one")
            if joined["resp_len"].isna().any():
                raise ValueError(f"{arm}/{split}: missing source responses")
            arm_counts[arm][split] = cap_counts(joined, cap)
            outputs[arm][split] = _sha256(path)
            print(f"[prepare] {arm}/{split}: {arm_counts[arm][split]}", flush=True)
    inputs["processed"] = {f"{s}.parquet": _sha256(data_dir / f"{s}.parquet") for s in ("train", "val", "test")}
    report = {"cap": cap, "stages": counts, "arms": arm_counts, "input_sha256": inputs, "output_sha256": outputs}
    (out / "cap_report.json").write_text(json.dumps(report, indent=2))
    return report
