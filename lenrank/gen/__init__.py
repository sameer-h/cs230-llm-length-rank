"""Response-length labels from Qwen2.5-1.5B-Instruct under the proposal's nested budget design.

One fixed model answers English first-turn LMSYS-Chat-1M prompts (Zheng et al., ICLR 2024):
Qwen2.5-1.5B-Instruct (Qwen Team, "Qwen2.5 Technical Report", arXiv:2412.15115, 2024) with
its default chat template and sampling settings and a 2,048-token cap, served with vLLM
(Kwon et al., "Efficient Memory Management for Large Language Model Serving with
PagedAttention", SOSP 2023). Prompts of each processed split are deduplicated by
prompt_hash and put in a seeded random order; `rank` is a prompt's position in that order
after prompts that are too long for the context budget are skipped.

    stage      split  ranks          sample_idx  generations
    test       test   0 .. 999       0 .. 19          20,000
    train_l1   train  0 .. 39,999    0                40,000
    train_l4   train  0 .. 9,999     1 .. 3           30,000
    train_l20  train  0 .. 1,999     4 .. 19          32,000
    val        val    0 .. 999       0 .. 3            4,000

The three training arms then spend the same 40,000 generations: arm_1x = 40,000 prompts x 1
(train_l1), arm_4x = the first 10,000 prompts x 4 (train_l1 + train_l4), arm_20x = the first
2,000 prompts x 20 (all three train stages). Total 122,000 generations plus 4,000 for val.

Modules:
    generate      chunked, resumable generation (vLLM; Hugging Face transformers as fallback)
    make_arms     training arms written in the processed-split schema
    analyze_gen   length statistics, resampling ceiling, throughput and cost projection

This file holds the definitions the three modules share.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

DEFAULT_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
MODEL_TAG = "qwen2.5-1.5b-instruct"  # value of the `model` column in the arm files
CHUNK_GLOB = "chunk_*.parquet"
STAGE_CONFIG = "stage.json"
CHUNK_META_KEY = b"lenrank_gen"  # parquet key-value metadata written with every chunk

# Salt per split so the three permutations are independent for the same --seed.
SPLIT_SALT = {"train": 0, "val": 1, "test": 2}


@dataclass(frozen=True)
class Stage:
    """Prompts with rank in [0, n_prompts) of `split`, samples [sample_start, sample_end)."""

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
# arm name -> (stage whose prompt count sets the arm's prompts, samples per prompt)
ARMS = {"arm_1x": ("train_l1", 1), "arm_4x": ("train_l4", 4), "arm_20x": ("train_l20", 20)}
BUDGET_MAIN = sum(STAGES[s].n_gen for s in ("test", *TRAIN_STAGES))  # 122,000
BUDGET_VAL = STAGES["val"].n_gen  # 4,000


def stage_target(stage: Stage, size_scale: float = 1.0) -> int:
    """Prompt count of a stage after scaling (rounded up; scale 1 is the proposal's design)."""
    if size_scale == 1.0:
        return stage.n_prompts
    return max(1, math.ceil(stage.n_prompts * size_scale))


def prompt_table(data_dir: str | Path, split: str) -> pd.DataFrame:
    """Unique prompts of a processed split sorted by prompt_hash: columns prompt_hash, prompt.

    The processed splits hold one row per (prompt_hash, answering model), so a prompt can
    appear several times (with case or whitespace variants of the same normalized text);
    the representative raw text is the one with the smallest conversation_id.
    """
    path = Path(data_dir).expanduser() / f"{split}.parquet"
    df = pd.read_parquet(path, columns=["conversation_id", "prompt", "prompt_hash"])
    df = df.sort_values(["prompt_hash", "conversation_id"], kind="mergesort")
    df = df.drop_duplicates("prompt_hash", keep="first")
    return df[["prompt_hash", "prompt"]].reset_index(drop=True)


def unique_prompts(data_dir: str | Path, split: str, seed: int = 0) -> pd.DataFrame:
    """`prompt_table` in a seeded random order (row position = position in the permutation).

    The permutation is applied to the hash-sorted table, so the order depends only on the
    set of prompts, the split and the seed, not on the row order of the parquet file.
    """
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
