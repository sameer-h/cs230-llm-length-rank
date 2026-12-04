"""Small offline fixtures for tests."""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd

SPECIAL_TOKENS = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"]

LONG_WORDS = ["essay", "explain", "detailed", "story", "write", "describe", "code", "article"]
SHORT_WORDS = ["hi", "hello", "yes", "no", "thanks", "name", "one", "word"]
FILLER_WORDS = [
    "the", "a", "about", "please", "what", "is", "my", "for", "and", "of", "to", "in",
    "python", "history", "science", "music", "food", "travel", "math", "sports", "list",
]
VOCAB_WORDS = LONG_WORDS + SHORT_WORDS + FILLER_WORDS


def build_tiny_tokenizer(save_dir: str | os.PathLike):
    """Create and save a tiny word-level tokenizer."""
    from tokenizers import Tokenizer, models, pre_tokenizers, processors
    from transformers import PreTrainedTokenizerFast

    vocab = {tok: i for i, tok in enumerate(SPECIAL_TOKENS)}
    for w in VOCAB_WORDS:
        vocab.setdefault(w, len(vocab))
    for model_tag in ["[model-a]", "[model-b]", "[model-c]"]:
        vocab.setdefault(model_tag, len(vocab))

    tok = Tokenizer(models.WordLevel(vocab=vocab, unk_token="[UNK]"))
    tok.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    tok.post_processor = processors.TemplateProcessing(
        single="[CLS] $A [SEP]",
        pair="[CLS] $A [SEP] $B [SEP]",
        special_tokens=[("[CLS]", vocab["[CLS]"]), ("[SEP]", vocab["[SEP]"])],
    )
    fast = PreTrainedTokenizerFast(
        tokenizer_object=tok,
        unk_token="[UNK]",
        pad_token="[PAD]",
        cls_token="[CLS]",
        sep_token="[SEP]",
        mask_token="[MASK]",
        model_max_length=512,
    )
    Path(save_dir).mkdir(parents=True, exist_ok=True)
    fast.save_pretrained(save_dir)
    return fast


def build_tiny_encoder(save_dir: str | os.PathLike, seed: int = 0) -> str:
    """Save a tiny random DistilBERT plus the tiny tokenizer into `save_dir`."""
    import torch
    from transformers import DistilBertConfig, DistilBertModel

    tok = build_tiny_tokenizer(save_dir)
    torch.manual_seed(seed)
    cfg = DistilBertConfig(
        vocab_size=len(tok),
        dim=32,
        hidden_dim=64,
        n_layers=2,
        n_heads=2,
        max_position_embeddings=512,
        pad_token_id=tok.pad_token_id,
    )
    DistilBertModel(cfg).save_pretrained(save_dir)
    return str(save_dir)


def make_fake_processed(n: int = 600, models_: tuple[str, ...] = ("model-a", "model-b"), seed: int = 0) -> pd.DataFrame:
    """Return a small DataFrame in the processed schema."""
    rng = np.random.default_rng(seed)
    rows = []
    for k in range(n):
        n_words = int(rng.integers(2, 12))
        words = list(rng.choice(VOCAB_WORDS, size=n_words))
        n_long = sum(w in LONG_WORDS for w in words)
        n_short = sum(w in SHORT_WORDS for w in words)
        model = models_[k % len(models_)]
        mult = 1.0 + 0.5 * models_.index(model)
        mu = np.log(60.0 * mult) + 0.6 * n_long - 0.6 * n_short
        resp_len = int(max(1, round(np.exp(mu + 0.3 * rng.standard_normal()))))
        prompt = " ".join(words)
        rows.append(
            dict(
                conversation_id=f"c{k:06d}",
                model=model,
                prompt=prompt,
                prompt_hash=f"h{k:06d}",
                prompt_len=np.int32(n_words),
                resp_len=np.int32(resp_len),
            )
        )
    return pd.DataFrame(rows)
