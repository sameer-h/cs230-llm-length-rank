"""Synthetic raw conversations in the LMSYS-Chat-1M parquet schema.

LMSYS-Chat-1M (Zheng et al., "LMSYS-Chat-1M: A Large-Scale Real-World LLM Conversation
Dataset", ICLR 2024; Hugging Face id `lmsys/lmsys-chat-1m`) is distributed as parquet
files with the columns

    conversation_id: string
    model: string
    conversation: list<struct<content: string, role: string>>
    turn: int64
    language: string
    openai_moderation: list<struct<...>>
    redacted: bool

The real dataset is gated and cannot be downloaded in offline environments, so this module
writes small files with the same schema for tests and smoke runs. The generator includes the
quirks the preparation pipeline must handle:

* several answering models with different length multipliers, plus rare models with only a
  handful of rows;
* non-English rows, empty prompts and empty replies;
* server error strings in place of a reply (the FastChat serving stack used to collect the
  data emits "NETWORK ERROR DUE TO HIGH TRAFFIC. ..." and "(error_code: N)" suffixes);
* conversations whose first message is not from the user, and single-message conversations;
* multi-turn conversations (only the first exchange is used downstream);
* duplicate prompts: the same prompt answered several times by the same model (with
  different reply lengths) and by different models, including case, whitespace and Unicode
  width variants that normalize to the same text;
* a hard max-new-tokens cap on one model (`CAP_MODEL`), so many of its replies have exactly
  `CAP_LEN` tokens, which exercises the cap detector in `lenrank.data.analyze`.

Every word comes from `lenrank.testing_utils.VOCAB_WORDS`, so with the tiny word-level test
tokenizer the reply length in tokens equals the number of generated words.

CLI:
    python -m lenrank.data.synthetic --out_dir data/synthetic_raw --n 5000 --seed 0
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import NamedTuple

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from lenrank.testing_utils import LONG_WORDS, SHORT_WORDS, VOCAB_WORDS

MESSAGE_TYPE = pa.struct([("content", pa.string()), ("role", pa.string())])
MODERATION_TYPE = pa.struct([("flagged", pa.bool_())])
RAW_SCHEMA = pa.schema(
    [
        ("conversation_id", pa.string()),
        ("model", pa.string()),
        ("conversation", pa.list_(MESSAGE_TYPE)),
        ("turn", pa.int64()),
        ("language", pa.string()),
        ("openai_moderation", pa.list_(MODERATION_TYPE)),
        ("redacted", pa.bool_()),
    ]
)


class ModelSpec(NamedTuple):
    name: str
    weight: float  # share of conversations answered by this model
    mult: float  # multiplier on the median reply length
    cap: int | None  # hard max-new-tokens cap (in words), or None


CAP_MODEL = "alpaca-13b"
CAP_LEN = 128

# Model names follow the LMSYS-Chat-1M model list. The two last entries are rare on purpose.
MODEL_SPECS: tuple[ModelSpec, ...] = (
    ModelSpec("vicuna-13b", 0.35, 1.0, None),
    ModelSpec("koala-13b", 0.15, 0.7, None),
    ModelSpec(CAP_MODEL, 0.15, 0.8, CAP_LEN),
    ModelSpec("llama-2-13b-chat", 0.15, 1.8, None),
    ModelSpec("chatglm-6b", 0.12, 1.2, None),
    ModelSpec("gpt-4", 0.05, 1.5, None),
    ModelSpec("dolly-v2-12b", 0.02, 0.9, None),
    ModelSpec("fastchat-t5-3b", 0.01, 0.6, None),
)

BASE_LEN = 80.0  # median reply length (words) of a neutral prompt for a model with mult 1
WORD_EFFECT = 0.5  # log-length shift per long/short cue word (capped at 3 cues each)
RESAMPLE_SIGMA = 0.5  # log-normal noise: two replies to the same prompt differ by this much
MAX_REPLY_LEN = 3000

NON_ENGLISH = ("Portuguese", "Spanish", "Chinese", "Russian", "German", "French", "unknown")
ERROR_REPLIES = (
    "**NETWORK ERROR DUE TO HIGH TRAFFIC. PLEASE REGENERATE OR REFRESH THIS PAGE.**",
    "NETWORK ERROR DUE TO HIGH TRAFFIC. PLEASE REGENERATE OR REFRESH THIS PAGE.",
    "**NETWORK ERROR DUE TO HIGH TRAFFIC. PLEASE REGENERATE OR REFRESH THIS PAGE.**\n\n(error_code: 50004)",
    "$MODERATION$ YOUR INPUT VIOLATES OUR CONTENT MODERATION GUIDELINES.",
)
EMPTY_TEXTS = ("", " ", "\n\n")

# Probabilities of each quirk (drawn independently per conversation).
P_NON_ENGLISH = 0.12
P_ERROR = 0.03
P_EMPTY_REPLY = 0.02
P_EMPTY_PROMPT = 0.005
P_ASSISTANT_FIRST = 0.01
P_SINGLE_MESSAGE = 0.005
P_MULTI_TURN = 0.25
P_COMMON_PROMPT = 0.30  # draw the prompt from a Zipf-weighted pool of generic prompts
P_VARIANT = 0.30  # surface variant (case, whitespace, full-width) of a common prompt
COMMON_POOL_SIZE = 300


def _words(rng: np.random.Generator, n: int) -> str:
    return " ".join(rng.choice(VOCAB_WORDS, size=int(n)))


def _length_mu(prompt: str, mult: float) -> float:
    """Log-median reply length implied by a prompt's cue words (same prompt, same mu)."""
    toks = prompt.lower().split()
    n_long = min(3, sum(t in LONG_WORDS for t in toks))
    n_short = min(3, sum(t in SHORT_WORDS for t in toks))
    return float(np.log(BASE_LEN * mult) + WORD_EFFECT * (n_long - n_short))


def _to_fullwidth(text: str) -> str:
    """Map ASCII letters to their full-width forms (NFKC maps them back)."""
    return "".join(chr(ord(c) + 0xFEE0) if c.isascii() and c.isalpha() else c for c in text)


def _surface_variant(text: str, kind: int) -> str:
    """Return a variant of `text` that normalizes (NFKC, lowercase, whitespace) to the same string."""
    variants = (
        lambda s: s.capitalize(),
        lambda s: s.upper(),
        lambda s: s + " ",
        lambda s: "\n" + s,
        lambda s: s.replace(" ", "  "),
        lambda s: s.replace(" ", " ", 1),
        _to_fullwidth,
    )
    return variants[kind % len(variants)](text)


def make_synthetic_lmsys(n: int = 5000, seed: int = 0) -> pa.Table:
    """Return `n` synthetic conversations as a pyarrow Table with the LMSYS-Chat-1M schema."""
    rng = np.random.default_rng(seed)
    names = [m.name for m in MODEL_SPECS]
    weights = np.array([m.weight for m in MODEL_SPECS], dtype=float)
    model_idx = rng.choice(len(MODEL_SPECS), size=n, p=weights / weights.sum())

    # Pool of short, generic prompts drawn with Zipf weights: in real chat logs the most
    # repeated prompts are greetings and short questions.
    pool_rng = np.random.default_rng(seed + 10_007)
    pool = [_words(pool_rng, k) for k in pool_rng.integers(1, 7, size=COMMON_POOL_SIZE)]
    zipf = 1.0 / np.arange(1, COMMON_POOL_SIZE + 1) ** 1.1
    use_common = rng.random(n) < P_COMMON_PROMPT
    common_idx = rng.choice(COMMON_POOL_SIZE, size=n, p=zipf / zipf.sum())
    use_variant = rng.random(n) < P_VARIANT
    variant_kind = rng.integers(0, 7, size=n)
    random_prompt_len = rng.integers(3, 26, size=n)

    non_english = rng.random(n) < P_NON_ENGLISH
    lang_choice = rng.integers(0, len(NON_ENGLISH), size=n)
    is_error = rng.random(n) < P_ERROR
    error_kind = rng.integers(0, len(ERROR_REPLIES) + 2, size=n)  # last two: partial reply kinds
    empty_reply = rng.random(n) < P_EMPTY_REPLY
    empty_prompt = rng.random(n) < P_EMPTY_PROMPT
    assistant_first = rng.random(n) < P_ASSISTANT_FIRST
    single_message = rng.random(n) < P_SINGLE_MESSAGE
    n_extra_turns = np.where(rng.random(n) < P_MULTI_TURN, rng.integers(1, 3, size=n), 0)
    noise = RESAMPLE_SIGMA * rng.standard_normal(n)

    conv_ids: list[str] = []
    conversations: list[list[dict]] = []
    turns = np.empty(n, dtype=np.int64)
    languages: list[str] = []
    moderation: list[list[dict]] = []
    for i in range(n):
        spec = MODEL_SPECS[model_idx[i]]
        if use_common[i]:
            base_prompt = pool[common_idx[i]]
            prompt = _surface_variant(base_prompt, variant_kind[i]) if use_variant[i] else base_prompt
        else:
            base_prompt = _words(rng, random_prompt_len[i])
            prompt = base_prompt
        mu = _length_mu(base_prompt, spec.mult)
        length = int(np.clip(np.rint(np.exp(mu + noise[i])), 1, MAX_REPLY_LEN))
        if spec.cap is not None:
            length = min(length, spec.cap)
        reply = _words(rng, length)

        if empty_prompt[i]:
            prompt = EMPTY_TEXTS[i % len(EMPTY_TEXTS)]
        if is_error[i]:
            k = error_kind[i]
            half = " ".join(reply.split()[: max(1, length // 2)])
            if k < len(ERROR_REPLIES):
                reply = ERROR_REPLIES[k]
            elif k == len(ERROR_REPLIES):
                reply = f"{half}\n\n(error_code: 4)"  # stream failed after a partial reply
            else:
                reply = f"{half} ▌"  # interrupted stream, cursor glyph left in place
        elif empty_reply[i]:
            reply = EMPTY_TEXTS[i % len(EMPTY_TEXTS)]

        if single_message[i]:
            msgs = [{"content": prompt, "role": "user"}]
        elif assistant_first[i]:
            msgs = [{"content": reply, "role": "assistant"}, {"content": prompt, "role": "user"}]
        else:
            msgs = [{"content": prompt, "role": "user"}, {"content": reply, "role": "assistant"}]
            for _ in range(int(n_extra_turns[i])):
                msgs.append({"content": _words(rng, rng.integers(2, 15)), "role": "user"})
                msgs.append({"content": _words(rng, rng.integers(5, 120)), "role": "assistant"})

        conv_ids.append(rng.bytes(16).hex())
        conversations.append(msgs)
        turns[i] = sum(m["role"] == "user" for m in msgs)
        languages.append(NON_ENGLISH[lang_choice[i]] if non_english[i] else "English")
        moderation.append([{"flagged": False} for _ in msgs])

    return pa.table(
        {
            "conversation_id": pa.array(conv_ids, pa.string()),
            "model": pa.array([names[k] for k in model_idx], pa.string()),
            "conversation": pa.array(conversations, pa.list_(MESSAGE_TYPE)),
            "turn": pa.array(turns, pa.int64()),
            "language": pa.array(languages, pa.string()),
            "openai_moderation": pa.array(moderation, pa.list_(MODERATION_TYPE)),
            "redacted": pa.array(rng.random(n) < 0.05, pa.bool_()),
        },
        schema=RAW_SCHEMA,
    )


def write_synthetic(out_dir: str | Path, n: int = 5000, seed: int = 0, n_files: int = 3) -> list[Path]:
    """Write `n` synthetic conversations split over `n_files` parquet files; return their paths.

    File names mimic the Hugging Face layout (`train-00000-of-00003.parquet`). Each file has
    several row groups so streaming readers are exercised.
    """
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    table = make_synthetic_lmsys(n=n, seed=seed)
    bounds = np.linspace(0, n, n_files + 1).astype(int)
    paths = []
    for k in range(n_files):
        part = table.slice(bounds[k], bounds[k + 1] - bounds[k])
        path = out / f"train-{k:05d}-of-{n_files:05d}.parquet"
        pq.write_table(part, path, row_group_size=max(1, part.num_rows // 4))
        paths.append(path)
    return paths


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="Write synthetic LMSYS-Chat-1M-style parquet files.")
    p.add_argument("--out_dir", required=True)
    p.add_argument("--n", type=int, default=5000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--n_files", type=int, default=3)
    args = p.parse_args(argv)
    paths = write_synthetic(args.out_dir, n=args.n, seed=args.seed, n_files=args.n_files)
    print(f"Wrote {args.n} synthetic conversations to {len(paths)} files in {args.out_dir}")
    print(f"Capped model: {CAP_MODEL} (cap = {CAP_LEN} tokens)")


if __name__ == "__main__":
    main()
