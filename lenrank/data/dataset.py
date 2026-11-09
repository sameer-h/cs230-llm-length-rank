"""Prompt dataset, dynamic-padding collator and batch sampler for the length ranker.

Prompts are tokenized once up front with the fast (Rust) tokenizer and stored as a single
flat int32 array plus start/end offsets, which keeps memory small on 100k+ prompts and makes
batch assembly a cheap NumPy copy. Batches are padded only to the longest prompt in the
batch (dynamic padding), so short prompts stay cheap even with max_len=512.
"""
from __future__ import annotations

from pathlib import Path
from typing import Iterator, Sequence

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, Sampler

SPLITS = ("train", "val", "test")


# --------------------------------------------------------------------------------------
# Loading and deterministic subsampling
# --------------------------------------------------------------------------------------


def load_split(data_dir: str | Path, split: str, models: Sequence[str] | None = None) -> pd.DataFrame:
    """Read `<data_dir>/<split>.parquet`, keep the requested models, reset to a RangeIndex."""
    df = pd.read_parquet(Path(data_dir).expanduser() / f"{split}.parquet")
    if models is not None:
        df = df[df["model"].isin(list(models))]
    return df.reset_index(drop=True)


def subsample_positions(models: pd.Series | np.ndarray, max_per_model: int | None, seed: int = 0) -> np.ndarray:
    """Sorted row positions keeping at most `max_per_model` rows of each model.

    Sampling is without replacement and depends only on (seed, the rows of that model in
    file order), so a single-model training run and the per-model baselines see exactly the
    same training rows for the same cap and seed.
    """
    m = np.asarray(models)
    if max_per_model is None:
        return np.arange(len(m))
    keep = []
    for name in pd.unique(m):
        pos = np.flatnonzero(m == name)
        if len(pos) > max_per_model:
            pos = np.sort(np.random.default_rng(seed).choice(pos, size=max_per_model, replace=False))
        keep.append(pos)
    return np.sort(np.concatenate(keep)) if keep else np.zeros(0, dtype=np.int64)


def format_inputs(df: pd.DataFrame, condition_on_model: bool = False) -> list[str]:
    """Encoder input text; with conditioning the answering model is prefixed as "[model] "."""
    prompts = df["prompt"].astype(str)
    if condition_on_model:
        prompts = "[" + df["model"].astype(str) + "] " + prompts
    return prompts.tolist()


# --------------------------------------------------------------------------------------
# Dataset
# --------------------------------------------------------------------------------------


class PromptDataset(Dataset):
    """Pre-tokenized prompts with their response length and answering-model id.

    Args:
        df: rows in the processed schema (needs prompt, model, resp_len).
        tokenizer: a Hugging Face (fast) tokenizer; special tokens are added and prompts
            longer than `max_len` are truncated from the right.
        max_len: maximum number of tokens per prompt, including special tokens.
        condition_on_model: prefix "[model] " to every prompt.
        model_to_id: mapping from model name to integer group id; shared across splits so
            ids are consistent. Defaults to sorted unique models of `df`.
        tokenize_batch_size: number of prompts per tokenizer call.

    Each item is a dict with input_ids (np.int32 array), resp_len (float), group (int) and
    index (row position in `df`).
    """

    def __init__(
        self,
        df: pd.DataFrame,
        tokenizer,
        max_len: int = 512,
        condition_on_model: bool = False,
        model_to_id: dict[str, int] | None = None,
        tokenize_batch_size: int = 2048,
    ) -> None:
        if model_to_id is None:
            model_to_id = {m: i for i, m in enumerate(sorted(df["model"].unique()))}
        texts = format_inputs(df, condition_on_model)
        chunks: list[np.ndarray] = []
        lengths: list[np.ndarray] = []
        for start in range(0, len(texts), tokenize_batch_size):
            enc = tokenizer(
                texts[start : start + tokenize_batch_size],
                add_special_tokens=True,
                truncation=True,
                max_length=max_len,
                return_attention_mask=False,
                return_token_type_ids=False,
            )["input_ids"]
            lengths.append(np.fromiter((len(x) for x in enc), dtype=np.int64, count=len(enc)))
            chunks.append(np.fromiter((t for x in enc for t in x), dtype=np.int32, count=int(lengths[-1].sum())))
        n_tok = np.concatenate(lengths) if lengths else np.zeros(0, dtype=np.int64)
        self.flat = np.concatenate(chunks) if chunks else np.zeros(0, dtype=np.int32)
        self.ends = np.cumsum(n_tok)
        self.starts = self.ends - n_tok
        self.resp_len = df["resp_len"].to_numpy(dtype=np.float32)
        self.group = df["model"].map(model_to_id).to_numpy(dtype=np.int64)
        self.index = np.arange(len(df), dtype=np.int64)
        self.max_len = max_len
        self.model_to_id = dict(model_to_id)

    @property
    def n_tokens(self) -> np.ndarray:
        """Token count of each prompt after truncation (including special tokens)."""
        return self.ends - self.starts

    def subset(self, positions: np.ndarray) -> "PromptDataset":
        """A view over the given positions that shares the token buffer (no re-tokenizing).

        The `index` field keeps pointing at rows of the original DataFrame.
        """
        pos = np.asarray(positions, dtype=np.int64)
        sub = object.__new__(PromptDataset)
        sub.flat = self.flat
        sub.starts, sub.ends = self.starts[pos], self.ends[pos]
        sub.resp_len, sub.group, sub.index = self.resp_len[pos], self.group[pos], self.index[pos]
        sub.max_len, sub.model_to_id = self.max_len, self.model_to_id
        return sub

    def __len__(self) -> int:
        return len(self.starts)

    def __getitem__(self, i: int) -> dict:
        return {
            "input_ids": self.flat[self.starts[i] : self.ends[i]],
            "resp_len": float(self.resp_len[i]),
            "group": int(self.group[i]),
            "index": int(self.index[i]),
        }


class PadCollator:
    """Pad a list of items to the longest sequence in the batch (dynamic padding).

    `pad_to_multiple_of=8` rounds the padded length up, which helps fp16/bf16 tensor cores
    on CUDA; leave it None on CPU and MPS.
    """

    def __init__(self, pad_token_id: int, pad_to_multiple_of: int | None = None) -> None:
        self.pad_token_id = int(pad_token_id)
        self.pad_to_multiple_of = pad_to_multiple_of

    def __call__(self, items: list[dict]) -> dict[str, torch.Tensor]:
        lens = np.fromiter((len(it["input_ids"]) for it in items), dtype=np.int64, count=len(items))
        width = int(lens.max()) if len(items) else 0
        if self.pad_to_multiple_of:
            m = self.pad_to_multiple_of
            width = ((width + m - 1) // m) * m
        ids = np.full((len(items), width), self.pad_token_id, dtype=np.int64)
        attn = (np.arange(width)[None, :] < lens[:, None]).astype(np.int64)
        for r, it in enumerate(items):
            ids[r, : lens[r]] = it["input_ids"]
        return {
            "input_ids": torch.from_numpy(ids),
            "attention_mask": torch.from_numpy(attn),
            "resp_len": torch.tensor([it["resp_len"] for it in items], dtype=torch.float32),
            "group": torch.tensor([it["group"] for it in items], dtype=torch.int64),
            "index": torch.tensor([it["index"] for it in items], dtype=torch.int64),
        }


def collate_fn(items: list[dict], pad_token_id: int = 0) -> dict[str, torch.Tensor]:
    """Functional form of `PadCollator` for quick use."""
    return PadCollator(pad_token_id)(items)


# --------------------------------------------------------------------------------------
# Batch sampler
# --------------------------------------------------------------------------------------


class EpochBatchSampler(Sampler[list[int]]):
    """Shuffled mini-batches, optionally each drawn from a single group (answering model).

    With `by_group=True` the indices of every group are shuffled and cut into batches of
    `batch_size`, and the batches of all groups are then shuffled together, so each step
    sees one model and every in-batch pair is a valid ranking pair. Batches smaller than
    `min_batch` are dropped (a single example has no pairs). Call `set_epoch` before each
    epoch for a fresh, reproducible order.
    """

    def __init__(
        self,
        groups: np.ndarray,
        batch_size: int,
        by_group: bool = False,
        seed: int = 0,
        min_batch: int = 1,
    ) -> None:
        self.groups = np.asarray(groups)
        self.batch_size = int(batch_size)
        self.by_group = bool(by_group)
        self.seed = int(seed)
        self.min_batch = int(min_batch)
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def _group_sizes(self) -> np.ndarray:
        if not self.by_group:
            return np.array([len(self.groups)])
        return np.unique(self.groups, return_counts=True)[1]

    def __len__(self) -> int:
        sizes = self._group_sizes()
        full, rem = sizes // self.batch_size, sizes % self.batch_size
        return int(full.sum() + (rem >= max(self.min_batch, 1)).sum())

    def batches(self) -> list[np.ndarray]:
        rng = np.random.default_rng([self.seed, self.epoch])
        if self.by_group:
            pools = [np.flatnonzero(self.groups == g) for g in np.unique(self.groups)]
        else:
            pools = [np.arange(len(self.groups))]
        out: list[np.ndarray] = []
        for pool in pools:
            perm = rng.permutation(pool)
            cuts = np.arange(self.batch_size, len(perm), self.batch_size)
            out.extend(b for b in np.split(perm, cuts) if len(b) >= max(self.min_batch, 1))
        order = rng.permutation(len(out))
        return [out[k] for k in order]

    def __iter__(self) -> Iterator[list[int]]:
        for b in self.batches():
            yield b.tolist()
