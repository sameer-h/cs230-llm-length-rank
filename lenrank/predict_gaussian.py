"""Evaluate a saved Gaussian or censored log-normal checkpoint on a selected split."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from transformers import AutoTokenizer

from lenrank import dist, gaussian, lognormal, train
from lenrank.data.dataset import PadCollator, PromptDataset, load_split
from lenrank.models.encoder import LengthRanker


def predict_split(run_dir: str | Path, data_dir: str | Path, split: str, device: str = "auto",
                  batch_size: int = 64, expected_loss: str | None = None) -> Path:
    run_dir, data_dir = Path(run_dir), Path(data_dir)
    dest = run_dir / f"{split}.parquet"
    if dest.exists():
        raise FileExistsError(f"refusing to overwrite {dest}")
    checkpoint = torch.load(run_dir / "model.pt", map_location="cpu", weights_only=True)
    loss = checkpoint["loss"]
    if loss not in train.PARAMETRIC_HEADS or (expected_loss is not None and loss != expected_loss):
        raise ValueError(f"checkpoint is not a {expected_loss or 'supported parametric'} model")
    if loss == "lognormal" and checkpoint.get("evaluation_policy") not in lognormal.EVALUATION_POLICIES:
        raise ValueError("unsupported lognormal observation/evaluation policy")
    expected_hash = (checkpoint.get("data_sha256") or {}).get(split)
    if expected_hash is not None:
        from lenrank.gen.prepare_experiment import _sha256
        if _sha256(data_dir / f"{split}.parquet") != expected_hash:
            raise ValueError(f"{split} data fingerprint differs from the training checkpoint")
    models = checkpoint["models"]
    df = load_split(data_dir, split, models)
    if df.empty:
        raise ValueError(f"{split} has no rows for the checkpoint's models")
    revision = checkpoint.get("encoder_revision")
    tokenizer = AutoTokenizer.from_pretrained(checkpoint["encoder"], revision=revision)
    dataset = PromptDataset(df, tokenizer, max_len=checkpoint["max_len"],
                            condition_on_model=checkpoint["condition_on_model"],
                            model_to_id={m: i for i, m in enumerate(models)})
    dev = train.resolve_device(device)
    dtype = train.resolve_amp_dtype(dev)
    model = LengthRanker(checkpoint["encoder"], n_outputs=2, pooling=checkpoint["pooling"],
                         dropout=checkpoint["dropout"], revision=revision).to(dev)
    model.load_state_dict(checkpoint["state_dict"])
    postprocess = (lambda out: lognormal.parameters(out, checkpoint["lognormal_sigma_floor"])) \
        if loss in train.LOGNORMAL_HEADS else (lambda out: gaussian.parameters(
            out, checkpoint["gaussian_scale"], checkpoint["gaussian_sigma_floor"]))
    params, _ = train.predict(
        model, dataset, PadCollator(tokenizer.pad_token_id, pad_to_multiple_of=8 if dev.type == "cuda" else None),
        dev, dtype, batch_size, postprocess=postprocess, out_dim=2)
    cap = checkpoint["cap"]
    distribution = lognormal if loss in train.LOGNORMAL_HEADS else gaussian
    score = (lognormal.mean(params[:, 0], params[:, 1]) if loss == "lognormal"
             else distribution.capped_mean(params[:, 0], params[:, 1], cap))
    cens = dist.censored_flags(df["resp_len"], cap, df["censored"] if "censored" in df else None)
    extra = {"censored": cens}
    if "prompt_hash" in df:
        extra["prompt_hash"] = df["prompt_hash"].to_numpy()
    if loss in train.LOGNORMAL_HEADS:
        extra.update(lognormal.prediction_columns(params[:, 0], params[:, 1],
                                                 cap if loss == "lognormal_censored" else None))
        q = None
    else:
        extra.update(pred_mean=params[:, 0], pred_sigma=params[:, 1], pred_capped_mean=score)
        q = gaussian.quantiles(params[:, 0], params[:, 1], list(dist.DEFAULT_QUANTILES.values()))
        if loss == "gaussian_censored":
            q = np.clip(q, 1, cap)
    if q is not None:
        extra.update({name: q[:, i] for i, name in enumerate(dist.DEFAULT_QUANTILES)})
    if "sample_idx" in df:
        extra["sample_idx"] = df["sample_idx"].to_numpy()
    train.write_predictions(df, score, dest, extra)
    meta_path = run_dir / "meta.json"
    if not meta_path.exists():
        meta_path.write_text(json.dumps({k: v for k, v in checkpoint.items() if k != "state_dict"}, indent=2))
    return dest


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run_dir", required=True)
    parser.add_argument("--data_dir", required=True)
    parser.add_argument("--split", required=True, choices=["val", "test"])
    parser.add_argument("--device", default="auto")
    parser.add_argument("--batch_size", type=int, default=64)
    args = parser.parse_args(argv)
    print(predict_split(args.run_dir, args.data_dir, args.split, args.device, args.batch_size))


if __name__ == "__main__":
    main()
