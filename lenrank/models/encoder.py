"""Transformer encoder with a linear scoring head.

DistilBERT (Sanh et al., "DistilBERT, a distilled version of BERT: smaller, faster, cheaper
and lighter", 2019) is the default encoder, as in S3 (Jin et al. 2023) and Fu et al. (2024),
which both predict response length from the prompt with a small BERT-style model.
"""
from __future__ import annotations

import torch
from torch import nn


class LengthRanker(nn.Module):
    """AutoModel encoder + pooling + dropout + Linear(hidden, n_outputs).

    Args:
        encoder_name_or_path: Hub id (e.g. "distilbert-base-uncased") or a local directory.
        n_outputs: 1 for a scalar score (regression / ranking losses), K for K length buckets.
        pooling: "mean" (attention-masked mean of the last hidden states) or "cls"
            (first token, the BERT [CLS] position).
        dropout: dropout applied to the pooled vector before the head.
        encoder_dropout: if given, the rate of every dropout inside the encoder (hidden states and
            attention weights); None keeps the pretrained configuration (0.1 for DistilBERT).

    forward() returns shape (B,) when n_outputs == 1, else (B, n_outputs). Higher scalar
    score = longer predicted response.
    """

    def __init__(
        self,
        encoder_name_or_path: str,
        n_outputs: int = 1,
        pooling: str = "mean",
        dropout: float = 0.1,
        encoder_dropout: float | None = None,
        **from_pretrained_kwargs,
    ) -> None:
        super().__init__()
        from transformers import AutoModel

        if pooling not in ("mean", "cls"):
            raise ValueError(f"pooling must be 'mean' or 'cls', got {pooling!r}")
        if encoder_dropout is not None and not 0.0 <= encoder_dropout < 1.0:
            raise ValueError(f"encoder_dropout must be in [0, 1), got {encoder_dropout!r}")
        self.encoder = AutoModel.from_pretrained(encoder_name_or_path, **from_pretrained_kwargs)
        if encoder_dropout is not None:
            # The config names differ by architecture; the modules are what training actually uses.
            for name in ("dropout", "attention_dropout", "hidden_dropout_prob", "attention_probs_dropout_prob"):
                if hasattr(self.encoder.config, name):
                    setattr(self.encoder.config, name, float(encoder_dropout))
            for module in self.encoder.modules():
                if isinstance(module, nn.Dropout):
                    module.p = float(encoder_dropout)
        hidden = int(self.encoder.config.hidden_size)
        self.pooling = pooling
        self.n_outputs = int(n_outputs)
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Linear(hidden, self.n_outputs)
        # BERT-style head initialization (Devlin et al. 2019): N(0, 0.02), zero bias.
        nn.init.normal_(self.head.weight, std=0.02)
        nn.init.zeros_(self.head.bias)

    def pool(self, hidden: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        """Pool token states (B, T, H) to (B, H) in float32."""
        hidden = hidden.float()
        if self.pooling == "cls":
            return hidden[:, 0]
        m = attention_mask.unsqueeze(-1).to(hidden.dtype)
        return (hidden * m).sum(dim=1) / m.sum(dim=1).clamp_min(1.0)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        out = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        pooled = self.pool(out.last_hidden_state, attention_mask)
        logits = self.head(self.dropout(pooled))
        return logits.squeeze(-1) if self.n_outputs == 1 else logits
