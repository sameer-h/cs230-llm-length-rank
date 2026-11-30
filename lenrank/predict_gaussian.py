"""Evaluate a saved Gaussian checkpoint on an explicitly selected split."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from transformers import AutoTokenizer

from lenrank import dist, gaussian, train
from lenrank.data.dataset import PadCollator, PromptDataset, load_split
from lenrank.models.encoder import LengthRanker


def predict_split(run_dir: str | Path, data_dir: str | Path, split: str, device: str = "auto",
                  batch_size: int = 64) -> Path:
    run_dir, data_dir = Path(run_dir), Path(data_dir)
    dest = run_dir / f"{split}.parquet"
    if dest.exists():
        raise FileExistsError(f"refusing to overwrite {dest}")
    checkpoint = torch.load(run_dir / "model.pt", map_location="cpu", weights_only=True)
    if checkpoint["loss"] != "gaussian":
        raise ValueError("checkpoint is not a Gaussian model")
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
    params, _ = train.predict(
        model, dataset, PadCollator(tokenizer.pad_token_id, pad_to_multiple_of=8 if dev.type == "cuda" else None),
        dev, dtype, batch_size, postprocess=lambda out: gaussian.parameters(
            out, checkpoint["gaussian_scale"], checkpoint["gaussian_sigma_floor"]), out_dim=2)
    cap = checkpoint["cap"]
    score = gaussian.capped_mean(params[:, 0], params[:, 1], cap)
    cens = dist.censored_flags(df["resp_len"], cap, df["censored"] if "censored" in df else None)
    extra = {"prompt_hash": df["prompt_hash"].to_numpy(), "censored": cens, "pred_mean": params[:, 0],
             "pred_sigma": params[:, 1], "pred_capped_mean": score}
    q = gaussian.quantiles(params[:, 0], params[:, 1], list(dist.DEFAULT_QUANTILES.values()))
    extra.update({name: q[:, i] for i, name in enumerate(dist.DEFAULT_QUANTILES)})
    if "sample_idx" in df:
        extra["sample_idx"] = df["sample_idx"].to_numpy()
    train.write_predictions(df, score, dest, extra)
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
