"""Build the processed prompt -> response-length dataset from LMSYS-Chat-1M.

Source: LMSYS-Chat-1M (Zheng et al., "LMSYS-Chat-1M: A Large-Scale Real-World LLM
Conversation Dataset", ICLR 2024), Hugging Face id `lmsys/lmsys-chat-1m` (gated: accept the
license on the Hub and run `huggingface-cli login` first). One row per conversation; we keep
the first exchange only: the first user message is the prompt and the first assistant reply
defines the label `resp_len`, its length in tokens of a fixed label tokenizer (default
`gpt2`, the GPT-2 byte-level BPE of Radford et al. 2019).

Pipeline (one parquet file at a time, so peak memory stays well below 16 GB):

1. Read only the needed columns in record batches and extract the first two messages with
   vectorized pyarrow kernels (`list_element`, `struct_field`).
2. Apply the filter funnel below; every step is counted and reported.
3. Count tokens of prompt and reply in batches with the fast (Rust) tokenizer, without
   special tokens and without truncation.
4. Hash the normalized prompt, record repeated (prompt_hash, model) groups in
   `duplicates.parquet`, keep the first row per group, and split by prompt hash.

Filter funnel (in order):

    raw                         rows read from the source files
    first_turn_user_assistant   >= 2 messages, message 0 has role "user", message 1 "assistant"
    english                     language == "English" (the dataset's language tag)
    nonempty                    prompt and reply are non-empty after stripping whitespace
    not_error                   reply does not match any pattern in ERROR_PATTERNS
    resp_len_ge_1               reply has >= 1 label-tokenizer token
    dedup_prompt_model          first row per (prompt_hash, model)

Split rule: bucket = int(prompt_hash[:8], 16) % 10000; with fractions (0.8, 0.1, 0.1) a row
goes to train if bucket < 8000, val if bucket < 9000, else test. All copies of a prompt land
in the same split for every model, so common prompts (greetings, test messages) cannot leak
from train into evaluation.

CLI:
    python -m lenrank.data.prepare --source parquet --input_glob "raw/*.parquet" \
        --out_dir data/processed --label_tokenizer gpt2 --split_fracs 0.8 0.1 0.1
    python -m lenrank.data.prepare --source hf --out_dir data/processed
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
import time
import unicodedata
import warnings
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

HF_REPO_ID = "lmsys/lmsys-chat-1m"
RAW_COLUMNS = ["conversation_id", "model", "conversation", "language"]

PROCESSED_SCHEMA = pa.schema(
    [
        ("conversation_id", pa.string()),
        ("model", pa.string()),
        ("prompt", pa.string()),
        ("prompt_hash", pa.string()),
        ("prompt_len", pa.int32()),
        ("resp_len", pa.int32()),
    ]
)
DUPLICATES_SCHEMA = pa.schema(
    [
        ("prompt_hash", pa.string()),
        ("model", pa.string()),
        ("prompt_len", pa.int32()),
        ("resp_len", pa.int32()),
    ]
)
SPLITS = ("train", "val", "test")
SPLIT_MODULUS = 10_000

# Replies that are serving-stack messages rather than model output. The strings come from
# the FastChat serving code used to collect LMSYS-Chat-1M (lm-sys/FastChat,
# fastchat/constants.py and fastchat/serve/gradio_web_server.py). Patterns use RE2 syntax
# (pyarrow `match_substring_regex`) and are case-sensitive because the server messages are
# fixed upper-case strings. A reply that ends with an error code after partial output is
# also dropped: its length is cut short by the failure, not chosen by the model.
ERROR_PATTERNS: dict[str, str] = {
    # "**NETWORK ERROR DUE TO HIGH TRAFFIC. PLEASE REGENERATE OR REFRESH THIS PAGE.**",
    # with or without markdown asterisks and an "(error_code: N)" suffix.
    "network_error": r"NETWORK ERROR DUE TO HIGH TRAFFIC",
    # "(error_code: 50001)", "(error_code: 4)", also appended after partial output.
    "error_code": r"\(error_code:\s*\d+",
    # "$MODERATION$ YOUR INPUT VIOLATES OUR CONTENT MODERATION GUIDELINES."
    "moderation": r"\$MODERATION\$|YOUR INPUT VIOLATES OUR CONTENT MODERATION GUIDELINES",
    "conversation_limit": r"YOU HAVE REACHED THE CONVERSATION LENGTH LIMIT",
    "inactive_session": r"THIS SESSION HAS BEEN INACTIVE FOR TOO LONG",
    # API-backed models: "**API REQUEST ERROR** Reason: ..."
    "api_error": r"^\W*API REQUEST ERROR",
    # Streaming cursor glyph left at the end of an interrupted stream.
    "stream_cursor": r"\x{258C}\s*$",
}

FUNNEL_DESCRIPTIONS: dict[str, str] = {
    "raw": "rows read from the source parquet files",
    "first_turn_user_assistant": ">= 2 messages; message 0 role 'user', message 1 role 'assistant'",
    "english": "language == 'English'",
    "nonempty": "prompt and reply non-empty after stripping whitespace",
    "not_error": "reply matches no server-error pattern (ERROR_PATTERNS)",
    "resp_len_ge_1": "reply has >= 1 label-tokenizer token",
    "dedup_prompt_model": "first row per (prompt_hash, model)",
}
FILTER_STEPS = list(FUNNEL_DESCRIPTIONS)[:-1]


# ----------------------------------------------------------------------------- hashing / splits


def normalize_prompt(text: str) -> str:
    """NFKC-normalize, lowercase, collapse runs of whitespace to one space, strip."""
    return " ".join(unicodedata.normalize("NFKC", text).lower().split())


def prompt_hash(text: str) -> str:
    """SHA-1 hex digest of the normalized prompt (see `normalize_prompt`)."""
    return hashlib.sha1(normalize_prompt(text).encode("utf-8")).hexdigest()


def split_thresholds(split_fracs: Sequence[float]) -> np.ndarray:
    """Bucket thresholds [t_train, t_val] in [0, SPLIT_MODULUS] for train/val/test fractions."""
    fracs = np.asarray(split_fracs, dtype=float)
    if fracs.shape != (3,) or np.any(fracs < 0) or not np.isclose(fracs.sum(), 1.0):
        raise ValueError(f"split_fracs must be three non-negative numbers summing to 1, got {split_fracs}")
    return np.rint(np.cumsum(fracs)[:2] * SPLIT_MODULUS).astype(np.int64)


def hash_buckets(hashes: Sequence[str]) -> np.ndarray:
    """bucket = int(hash[:8], 16) % SPLIT_MODULUS for each hex hash."""
    return np.fromiter((int(h[:8], 16) % SPLIT_MODULUS for h in hashes), dtype=np.int64, count=len(hashes))


def assign_splits(hashes: Sequence[str], split_fracs: Sequence[float] = (0.8, 0.1, 0.1)) -> np.ndarray:
    """Split index per hash: 0 = train, 1 = val, 2 = test (deterministic, by prompt hash)."""
    return np.searchsorted(split_thresholds(split_fracs), hash_buckets(hashes), side="right")


# ----------------------------------------------------------------------------- tokenization


class TokenCounter:
    """Counts label-tokenizer tokens per text (no special tokens, no truncation).

    Accepts a Hub id (e.g. `gpt2`) or a local directory. Fast tokenizers are called through
    their Rust backend with batch encoding; a slow tokenizer falls back to the Python API.
    """

    def __init__(self, name_or_path: str):
        from transformers import AutoTokenizer

        self.name = str(name_or_path)
        self._tok = AutoTokenizer.from_pretrained(self.name)
        backend = getattr(self._tok, "backend_tokenizer", None)
        self._backend = None
        if backend is not None:
            from tokenizers import Tokenizer

            # Private copy so disabling truncation/padding cannot affect other users.
            self._backend = Tokenizer.from_str(backend.to_str())
            self._backend.no_truncation()
            self._backend.no_padding()
            self._encode = getattr(self._backend, "encode_batch_fast", self._backend.encode_batch)

    def __call__(self, texts: Sequence[str], batch_size: int = 2048) -> np.ndarray:
        out = np.zeros(len(texts), dtype=np.int64)
        for start in range(0, len(texts), batch_size):
            chunk = list(texts[start : start + batch_size])
            if self._backend is not None:
                lens = [len(e) for e in self._encode(chunk, add_special_tokens=False)]
            else:
                # Long inputs are expected here; only lengths are used, so the
                # "sequence length is longer than the maximum" warning is silenced.
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    ids = self._tok(
                        chunk, add_special_tokens=False, truncation=False, verbose=False,
                        return_attention_mask=False, return_token_type_ids=False,
                    )["input_ids"]
                lens = [len(x) for x in ids]
            out[start : start + len(chunk)] = lens
        return out


# ----------------------------------------------------------------------------- extraction


def _bool(arr) -> pa.ChunkedArray | pa.Array:
    return pc.fill_null(arr, False)


def _nonempty(texts) -> pa.ChunkedArray | pa.Array:
    return pc.greater(pc.fill_null(pc.utf8_length(pc.utf8_trim_whitespace(texts)), 0), 0)


def error_mask(replies) -> tuple[np.ndarray, dict[str, int]]:
    """Boolean mask of replies matching any ERROR_PATTERNS entry, plus per-pattern hit counts."""
    replies = pc.fill_null(replies, "")
    any_hit = np.zeros(len(replies), dtype=bool)
    hits: dict[str, int] = {}
    for name, pattern in ERROR_PATTERNS.items():
        m = pc.match_substring_regex(replies, pattern).to_numpy(zero_copy_only=False).astype(bool)
        hits[name] = int(m.sum())
        any_hit |= m
    return any_hit, hits


def extract_first_exchange(table: pa.Table) -> tuple[pa.Table, dict[str, int], dict[str, int]]:
    """Apply the text filters to raw rows and return the surviving first exchanges.

    Returns (table with conversation_id, model, prompt, reply; funnel counts for the steps
    raw..not_error; per-pattern error hit counts).
    """
    counts = {"raw": table.num_rows}
    conv = table["conversation"]
    has_two = pc.greater_equal(pc.fill_null(pc.list_value_length(conv), 0), 2)
    table = table.filter(has_two)  # list_element would fail on shorter lists
    first = pc.list_element(table["conversation"], 0)
    second = pc.list_element(table["conversation"], 1)
    ex = pa.table(
        {
            "conversation_id": table["conversation_id"],
            "model": table["model"],
            "language": table["language"],
            "role0": pc.struct_field(first, "role"),
            "role1": pc.struct_field(second, "role"),
            "prompt": pc.struct_field(first, "content"),
            "reply": pc.struct_field(second, "content"),
        }
    )
    ex = ex.filter(_bool(pc.and_(pc.equal(ex["role0"], "user"), pc.equal(ex["role1"], "assistant"))))
    counts["first_turn_user_assistant"] = ex.num_rows
    ex = ex.filter(_bool(pc.equal(ex["language"], "English")))
    counts["english"] = ex.num_rows
    ex = ex.filter(_bool(pc.and_(_nonempty(ex["prompt"]), _nonempty(ex["reply"]))))
    counts["nonempty"] = ex.num_rows
    is_err, hits = error_mask(ex["reply"])
    ex = ex.filter(pa.array(~is_err))
    counts["not_error"] = ex.num_rows
    return ex.select(["conversation_id", "model", "prompt", "reply"]), counts, hits


def _iter_raw_batches(path: str | Path, read_rows: int) -> Iterable[pa.Table]:
    pf = pq.ParquetFile(path)
    for batch in pf.iter_batches(batch_size=read_rows, columns=RAW_COLUMNS):
        yield pa.Table.from_batches([batch])


def process_file(
    path: str | Path,
    counter: TokenCounter,
    batch_size: int = 2048,
    read_rows: int = 50_000,
    max_rows: int | None = None,
) -> tuple[pa.Table, dict[str, int], dict[str, int]]:
    """Filter, tokenize and hash one raw parquet file.

    Returns (rows with conversation_id, model, prompt, prompt_hash, prompt_len, resp_len;
    funnel counts raw..resp_len_ge_1; error-pattern hit counts). `max_rows` caps raw rows read.
    """
    counts = dict.fromkeys(FILTER_STEPS, 0)
    hits = dict.fromkeys(ERROR_PATTERNS, 0)
    parts: list[pa.Table] = []
    n_read = 0
    for raw in _iter_raw_batches(path, read_rows):
        if max_rows is not None:
            raw = raw.slice(0, max(0, max_rows - n_read))
        if raw.num_rows == 0:
            break
        n_read += raw.num_rows
        ex, c, h = extract_first_exchange(raw)
        for k, v in c.items():
            counts[k] += v
        for k, v in h.items():
            hits[k] += v
        prompts = ex["prompt"].to_pylist()
        resp_len = counter(ex["reply"].to_pylist(), batch_size=batch_size)
        keep = resp_len >= 1
        counts["resp_len_ge_1"] += int(keep.sum())
        prompts = [p for p, k in zip(prompts, keep) if k]
        prompt_len = counter(prompts, batch_size=batch_size)
        keep_arr = pa.array(keep)
        parts.append(
            pa.table(
                {
                    "conversation_id": ex["conversation_id"].filter(keep_arr),
                    "model": ex["model"].filter(keep_arr),
                    "prompt": pa.array(prompts, pa.string()),
                    "prompt_hash": pa.array([prompt_hash(p) for p in prompts], pa.string()),
                    "prompt_len": pa.array(prompt_len.astype(np.int32)),
                    "resp_len": pa.array(resp_len[keep].astype(np.int32)),
                },
                schema=PROCESSED_SCHEMA,
            )
        )
        if max_rows is not None and n_read >= max_rows:
            break
    table = pa.concat_tables(parts) if parts else PROCESSED_SCHEMA.empty_table()
    return table, counts, hits


# ----------------------------------------------------------------------------- driver


def resolve_input_files(source: str, input_glob: str | None, hf_local_dir: str | None = None) -> list[str]:
    """List the raw parquet files, downloading LMSYS-Chat-1M from the Hub for `source == "hf"`."""
    if source == "hf":
        from huggingface_hub import snapshot_download

        local = snapshot_download(
            repo_id=HF_REPO_ID, repo_type="dataset", allow_patterns=["data/*.parquet"], local_dir=hf_local_dir
        )
        files = sorted(glob.glob(os.path.join(local, "data", "*.parquet")))
    elif source == "parquet":
        if not input_glob:
            raise ValueError("--input_glob is required with --source parquet")
        files = sorted(glob.glob(input_glob))
    else:
        raise ValueError(f"unknown source {source!r}")
    if not files:
        raise FileNotFoundError(f"no parquet files found (source={source}, input_glob={input_glob})")
    return files


def _funnel_table(counts: dict[str, int]) -> list[dict]:
    rows, prev = [], None
    for step, desc in FUNNEL_DESCRIPTIONS.items():
        kept = int(counts[step])
        rows.append({"step": step, "kept": kept, "dropped": 0 if prev is None else prev - kept, "description": desc})
        prev = kept
    return rows


def prepare(
    input_files: Sequence[str],
    out_dir: str | Path,
    label_tokenizer: str = "gpt2",
    split_fracs: Sequence[float] = (0.8, 0.1, 0.1),
    max_rows: int | None = None,
    batch_size: int = 2048,
    read_rows: int = 50_000,
    args: dict | None = None,
    verbose: bool = True,
) -> dict:
    """Run the full pipeline and write splits, duplicates.parquet and prep_stats.json to `out_dir`."""
    t0 = time.time()
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    thresholds = split_thresholds(split_fracs)
    counter = TokenCounter(label_tokenizer)

    counts = dict.fromkeys(FILTER_STEPS, 0)
    hits = dict.fromkeys(ERROR_PATTERNS, 0)
    parts = []
    for path in input_files:
        remaining = None if max_rows is None else max_rows - counts["raw"]
        if remaining is not None and remaining <= 0:
            break
        t_file = time.time()
        tab, c, h = process_file(path, counter, batch_size=batch_size, read_rows=read_rows, max_rows=remaining)
        for k, v in c.items():
            counts[k] += v
        for k, v in h.items():
            hits[k] += v
        parts.append(tab)
        if verbose:
            print(f"  {Path(path).name}: read {c['raw']:,} rows, kept {tab.num_rows:,} ({time.time() - t_file:.1f}s)")

    table = pa.concat_tables(parts) if parts else PROCESSED_SCHEMA.empty_table()
    df = table.to_pandas()

    # Repeated (prompt_hash, model) groups before dedup: resampling noise for the noise ceiling.
    group_size = df.groupby(["prompt_hash", "model"], sort=False)["resp_len"].transform("size").to_numpy()
    dups = df.loc[group_size >= 2, list(DUPLICATES_SCHEMA.names)].sort_values(["model", "prompt_hash"], kind="stable")
    pq.write_table(pa.Table.from_pandas(dups, schema=DUPLICATES_SCHEMA, preserve_index=False), out / "duplicates.parquet")

    df = df.loc[~df.duplicated(["prompt_hash", "model"], keep="first")].reset_index(drop=True)
    counts["dedup_prompt_model"] = len(df)
    split_idx = np.searchsorted(thresholds, hash_buckets(df["prompt_hash"].tolist()), side="right")

    split_counts, per_model = {}, {}
    for k, name in enumerate(SPLITS):
        part = df.loc[split_idx == k]
        pq.write_table(pa.Table.from_pandas(part, schema=PROCESSED_SCHEMA, preserve_index=False), out / f"{name}.parquet")
        split_counts[name] = int(len(part))
    ct = pd.crosstab(df["model"], pd.Categorical(np.asarray(SPLITS)[split_idx], categories=list(SPLITS)))
    ct = ct.reindex(columns=list(SPLITS), fill_value=0)
    ct["total"] = ct.sum(axis=1)
    ct = ct.sort_values("total", ascending=False)
    for model, row in ct.iterrows():
        per_model[str(model)] = {k: int(row[k]) for k in (*SPLITS, "total")}

    stats = {
        "dataset": f"{HF_REPO_ID} (Zheng et al., ICLR 2024)",
        "input_files": [str(p) for p in input_files],
        "label_tokenizer": str(label_tokenizer),
        "args": args or {},
        "funnel": _funnel_table(counts),
        "error_pattern_hits": hits,
        "error_patterns": ERROR_PATTERNS,
        "split_rule": (
            f"bucket = int(prompt_hash[:8], 16) % {SPLIT_MODULUS}; train if bucket < {thresholds[0]}, "
            f"val if bucket < {thresholds[1]}, else test"
        ),
        "split_thresholds": [int(t) for t in thresholds],
        "splits": split_counts,
        "per_model": per_model,
        "duplicates": {
            "n_groups": int(dups.groupby(["prompt_hash", "model"]).ngroups) if len(dups) else 0,
            "n_rows": int(len(dups)),
        },
        "elapsed_s": round(time.time() - t0, 2),
    }
    with open(out / "prep_stats.json", "w") as f:
        json.dump(stats, f, indent=2)
    if verbose:
        print_report(stats)
    return stats


def print_report(stats: dict, max_models: int = 30) -> None:
    """Print the filter funnel, split sizes and a per-model count table."""
    print("\nFilter funnel")
    print(f"  {'step':<28}{'kept':>12}{'dropped':>12}")
    for row in stats["funnel"]:
        dropped = "" if row["step"] == "raw" else f"{row['dropped']:,}"
        print(f"  {row['step']:<28}{row['kept']:>12,}{dropped:>12}")
    hits = {k: v for k, v in stats["error_pattern_hits"].items() if v}
    if hits:
        print("  error pattern hits: " + ", ".join(f"{k}={v:,}" for k, v in hits.items()))
    d = stats["duplicates"]
    print(f"  duplicates.parquet: {d['n_rows']:,} rows in {d['n_groups']:,} (prompt_hash, model) groups")
    print("Splits: " + ", ".join(f"{k}={v:,}" for k, v in stats["splits"].items()) + f"  ({stats['split_rule']})")
    print(f"\n  {'model':<28}{'train':>10}{'val':>9}{'test':>9}{'total':>10}")
    for model, c in list(stats["per_model"].items())[:max_models]:
        print(f"  {model:<28}{c['train']:>10,}{c['val']:>9,}{c['test']:>9,}{c['total']:>10,}")
    if len(stats["per_model"]) > max_models:
        print(f"  ... {len(stats['per_model']) - max_models} more models in prep_stats.json")
    print(f"Done in {stats['elapsed_s']:.1f}s")


def main(argv: list[str] | None = None) -> dict:
    p = argparse.ArgumentParser(description="Prepare LMSYS-Chat-1M prompt/response-length splits.")
    p.add_argument("--source", choices=["hf", "parquet"], default="hf")
    p.add_argument("--input_glob", default=None, help='e.g. "raw/*.parquet" (required for --source parquet)')
    p.add_argument("--hf_local_dir", default=None, help="optional download directory for --source hf")
    p.add_argument("--out_dir", default="data/processed")
    p.add_argument("--label_tokenizer", default="gpt2", help="Hub id or local tokenizer directory")
    p.add_argument("--split_fracs", type=float, nargs=3, default=[0.8, 0.1, 0.1])
    p.add_argument("--max_rows", type=int, default=None, help="cap on raw rows read (quick runs)")
    p.add_argument("--batch_size", type=int, default=2048, help="texts per tokenizer call")
    p.add_argument("--read_rows", type=int, default=50_000, help="raw rows per parquet read batch (memory)")
    args = p.parse_args(argv)
    files = resolve_input_files(args.source, args.input_glob, args.hf_local_dir)
    print(f"Preparing {len(files)} file(s) with label tokenizer {args.label_tokenizer!r}")
    return prepare(
        files, args.out_dir, label_tokenizer=args.label_tokenizer, split_fracs=args.split_fracs,
        max_rows=args.max_rows, batch_size=args.batch_size, read_rows=args.read_rows, args=vars(args),
    )


if __name__ == "__main__":
    main()
