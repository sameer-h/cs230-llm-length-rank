"""Generate response-length labels with Qwen2.5-1.5B-Instruct."""
from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

DEFAULT_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
MODEL_TAG = "qwen2.5-1.5b-instruct"
CHUNK_GLOB = "chunk_*.parquet"
STAGE_CONFIG = "stage.json"
CHUNK_META_KEY = b"lenrank_gen"

SPLIT_SALT = {"train": 0, "val": 1, "test": 2}


@dataclass(frozen=True)
class Stage:
    """One generation stage: which prompts and which samples."""

    name: str
    split: str
    n_prompts: int
    sample_start: int
    sample_end: int

    @property
    def n_samples(self) -> int:
        return self.sample_end - self.sample_start

    @property
    def n_gen(self) -> int:
        return self.n_prompts * self.n_samples


STAGE_ORDER = ("test", "train_l1", "train_l4", "train_l20", "val")
STAGES = {
    s.name: s
    for s in (
        Stage("test", "test", 1_000, 0, 20),
        Stage("train_l1", "train", 40_000, 0, 1),
        Stage("train_l4", "train", 10_000, 1, 4),
        Stage("train_l20", "train", 2_000, 4, 20),
        Stage("val", "val", 1_000, 0, 4),
    )
}
TRAIN_STAGES = ("train_l1", "train_l4", "train_l20")
ARMS = {"arm_1x": ("train_l1", 1), "arm_4x": ("train_l4", 4), "arm_20x": ("train_l20", 20)}
BUDGET_MAIN = sum(STAGES[s].n_gen for s in ("test", *TRAIN_STAGES))
BUDGET_VAL = STAGES["val"].n_gen


def stage_target(stage: Stage, size_scale: float = 1.0) -> int:
    """Number of prompts in a stage after scaling."""
    if size_scale == 1.0:
        return stage.n_prompts
    return max(1, math.ceil(stage.n_prompts * size_scale))


def prompt_table(data_dir: str | Path, split: str) -> pd.DataFrame:
    """Unique prompts of a processed split sorted by prompt_hash."""
    path = Path(data_dir).expanduser() / f"{split}.parquet"
    df = pd.read_parquet(path, columns=["conversation_id", "prompt", "prompt_hash"])
    df = df.sort_values(["prompt_hash", "conversation_id"], kind="mergesort")
    df = df.drop_duplicates("prompt_hash", keep="first")
    return df[["prompt_hash", "prompt"]].reset_index(drop=True)


def unique_prompts(data_dir: str | Path, split: str, seed: int = 0) -> pd.DataFrame:
    """Unique prompts of a split in a seeded random order."""
    df = prompt_table(data_dir, split)
    rng = np.random.default_rng(np.random.SeedSequence([int(seed), SPLIT_SALT[split]]))
    return df.iloc[rng.permutation(len(df))].reset_index(drop=True)


def chunk_paths(gen_dir: str | Path, stage: str) -> list[Path]:
    return sorted((Path(gen_dir) / stage).glob(CHUNK_GLOB))


def read_chunk_meta(path: str | Path) -> dict:
    """Metadata stored in a chunk's parquet footer (empty dict when absent)."""
    import pyarrow.parquet as pq

    md = pq.read_schema(path).metadata or {}
    raw = md.get(CHUNK_META_KEY)
    return json.loads(raw) if raw else {}


def read_stage_config(gen_dir: str | Path, stage: str) -> dict | None:
    path = Path(gen_dir) / stage / STAGE_CONFIG
    return json.loads(path.read_text()) if path.exists() else None


def read_stage(gen_dir: str | Path, stage: str, columns: list[str] | None = None) -> pd.DataFrame | None:
    """Concatenate all chunks of a stage (None when the stage has no chunks yet)."""
    paths = chunk_paths(gen_dir, stage)
    if not paths:
        return None
    frames = [pd.read_parquet(p, columns=columns) for p in paths]
    return pd.concat(frames, ignore_index=True)
