"""Fine-tune a DistilBERT length ranker on processed LMSYS-Chat-1M prompts.

One run trains one predictor (per-model predictors are separate runs). The encoder scores a
prompt; higher score = longer predicted response; the scheduler serves the lowest score first.

Example:
    python -m lenrank.train --data_dir data/processed --models vicuna-13b \
        --loss pairwise_weighted --run_name vicuna13b_pw --out_dir results/preds

Outputs in <out_dir>/<run_name>/:
    val.parquet, test.parquet   predictions on the FULL val and test splits of the selected
                                models (conversation_id, model, prompt_len, resp_len, score)
    meta.json                   method, loss, models, args, timing, device, throughput
    train_log.csv               step, epoch, loss, lr, elapsed_s
    val_history.csv             step, kendall_tau_b, weighted_pairwise_acc (monitoring subset)
    model.pt                    only with --save_model

Precision: bf16 autocast on CUDA GPUs that support it, fp16 autocast + GradScaler on older
CUDA GPUs (e.g. T4), fp32 on Apple MPS and CPU. Optimization follows standard BERT
fine-tuning (Devlin et al. 2019): AdamW (Loshchilov and Hutter 2019) without weight decay on
biases and LayerNorm, linear warmup then linear decay, gradient clipping at 1.0.
"""
from __future__ import annotations

import os

# Prompts are tokenized once in the main process; disabling Rust-side parallelism avoids the
# fork-after-parallelism deadlock warning when DataLoader workers are used.
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import argparse
import contextlib
import json
import math
import platform
import random
import sys
import time
import warnings
from collections import OrderedDict
from pathlib import Path
from typing import Callable, Sequence

import numpy as np
import pandas as pd
import torch
from scipy.stats import kendalltau
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from lenrank import losses as lossmod
from lenrank.data.dataset import EpochBatchSampler, PadCollator, PromptDataset, load_split, subsample_positions
from lenrank.models.encoder import LengthRanker

LOSSES = ("mse_log", "pairwise", "pairwise_weighted", "listmle", "bucket")
RANKING_LOSSES = ("pairwise", "pairwise_weighted", "listmle")
PRED_COLUMNS = ["conversation_id", "model", "prompt_len", "resp_len", "score"]
TRAIN_LOG_COLUMNS = ["step", "epoch", "loss", "lr", "elapsed_s"]
VAL_HISTORY_COLUMNS = ["step", "kendall_tau_b", "weighted_pairwise_acc"]


# --------------------------------------------------------------------------------------
# Evaluation helpers (self-contained; lenrank.metrics is the reference implementation)
# --------------------------------------------------------------------------------------


def _weighted_pairwise_accuracy(lengths, scores) -> float:
    """Fraction of pairs ordered correctly by score, each pair weighted by |L_i - L_j|.

    Tied scores count 0.5; pairs with equal lengths have weight 0. Runs in O(n log^2 n) with
    a vectorized bottom-up merge: items are sorted by length, and at each level every item in
    the right half of a block is compared (via searchsorted on score ranks) with all items in
    the left half, which are no longer than it. Each pair is counted at exactly one level.
    """
    L = np.asarray(lengths, dtype=np.float64).reshape(-1)
    s = np.asarray(scores, dtype=np.float64).reshape(-1)
    n = L.size
    if n < 2:
        return float("nan")
    order = np.argsort(L, kind="stable")
    a = L[order]
    r = np.unique(s[order], return_inverse=True)[1].reshape(-1).astype(np.int64)  # dense ranks
    R = int(r.max()) + 1
    pos = np.arange(n, dtype=np.int64)
    total = float(np.sum(a * pos - (np.cumsum(a) - a)))  # sum over i < j of (a_j - a_i)
    if total <= 0:
        return float("nan")
    correct = 0.0
    w = 1
    while w < n:
        block = pos // (2 * w)
        right = ((pos // w) % 2).astype(bool)
        kl = block[~right] * R + r[~right]
        o = np.argsort(kl, kind="stable")
        kl, al = kl[o], a[~right][o]
        csum = np.concatenate([[0.0], np.cumsum(al)])
        kb, ar = block[right] * R, a[right]
        base = np.searchsorted(kl, kb, side="left")
        lo = np.searchsorted(kl, kb + r[right], side="left")  # left items with a lower score
        hi = np.searchsorted(kl, kb + r[right], side="right")  # ... with a lower or equal score
        correct += float(np.sum(ar * (lo - base) - (csum[lo] - csum[base])))
        correct += 0.5 * float(np.sum(ar * (hi - lo) - (csum[hi] - csum[lo])))
        w *= 2
    return correct / total


def _weighted_pairwise_accuracy_bruteforce(lengths, scores) -> float:
    """O(n^2) reference for `_weighted_pairwise_accuracy` (tests only)."""
    L = np.asarray(lengths, dtype=np.float64)
    s = np.asarray(scores, dtype=np.float64)
    dL = L[None, :] - L[:, None]
    ds = s[None, :] - s[:, None]
    w = np.where(dL > 0, dL, 0.0)
    credit = np.where(ds > 0, 1.0, np.where(ds == 0, 0.5, 0.0))
    return float((w * credit).sum() / w.sum()) if w.sum() > 0 else float("nan")


def _within_model_metrics(lengths, scores, groups) -> dict[str, float]:
    """Kendall tau-b and weighted pairwise accuracy within each model, count-weighted mean.

    Ranking is evaluated within an answering model because each model has its own queue.
    """
    L = np.asarray(lengths, dtype=np.float64)
    s = np.asarray(scores, dtype=np.float64)
    g = np.asarray(groups)
    taus, waccs, ns = [], [], []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for k in pd.unique(g):
            m = g == k
            if m.sum() < 2:
                continue
            taus.append(float(kendalltau(L[m], s[m]).statistic))
            waccs.append(_weighted_pairwise_accuracy(L[m], s[m]))
            ns.append(float(m.sum()))

    def wmean(x):
        x, w = np.asarray(x, dtype=np.float64), np.asarray(ns, dtype=np.float64)
        ok = np.isfinite(x)
        return float(np.sum(x[ok] * w[ok]) / np.sum(w[ok])) if ok.any() else float("nan")

    return {"kendall_tau_b": wmean(taus), "weighted_pairwise_acc": wmean(waccs), "n": int(len(L))}


# --------------------------------------------------------------------------------------
# Device and precision
# --------------------------------------------------------------------------------------


def resolve_device(name: str = "auto") -> torch.device:
    """auto: cuda > mps > cpu."""
    if name == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        mps = getattr(torch.backends, "mps", None)
        if mps is not None and mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    return torch.device(name)


def resolve_amp_dtype(device: torch.device, precision: str = "auto") -> torch.dtype | None:
    """Autocast dtype, or None for fp32.

    auto: bf16 on CUDA when supported (Ampere and newer), fp16 on older CUDA GPUs such as
    the T4 (paired with a GradScaler), fp32 on MPS and CPU.
    """
    if precision == "fp32" or device.type != "cuda":
        if precision in ("bf16", "fp16") and device.type != "cuda":
            print(f"[train] --precision {precision} is CUDA-only; using fp32 on {device.type}")
        return None
    if precision == "bf16":
        return torch.bfloat16
    if precision == "fp16":
        return torch.float16
    return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16


def autocast_ctx(device: torch.device, amp_dtype: torch.dtype | None):
    if amp_dtype is None:
        return contextlib.nullcontext()
    return torch.autocast(device_type=device.type, dtype=amp_dtype)


def synchronize(device: torch.device) -> None:
    """Wait for queued kernels so wall-clock timings are meaningful."""
    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "mps":
        torch.mps.synchronize()


def empty_cache(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.empty_cache()
    elif device.type == "mps":
        torch.mps.empty_cache()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)  # also seeds CUDA and MPS generators


# --------------------------------------------------------------------------------------
# Model, loss, optimizer
# --------------------------------------------------------------------------------------


def make_loss_fn(
    loss: str, target_mean: float, target_std: float, bucket_edges: np.ndarray | None
) -> Callable[[torch.Tensor, dict], torch.Tensor]:
    """Return f(model_output, batch) -> scalar loss. Pairs stay within `batch['group']`."""

    def fn(out: torch.Tensor, batch: dict) -> torch.Tensor:
        lengths = batch["resp_len"].to(out.device)
        group = batch["group"].to(out.device)
        if loss == "mse_log":
            return lossmod.mse_log_loss(out, lengths, target_mean, target_std)
        if loss == "pairwise":
            return lossmod.pairwise_logistic_loss(out, lengths, weighted=False, group=group)
        if loss == "pairwise_weighted":
            return lossmod.pairwise_logistic_loss(out, lengths, weighted=True, group=group)
        if loss == "listmle":
            return lossmod.listmle_loss(out, lengths, group=group)
        if loss == "bucket":
            # Bucket ids are computed on CPU, then moved (cheap; avoids device-specific ops).
            ids = lossmod.assign_buckets(batch["resp_len"], bucket_edges)
            return lossmod.bucket_ce_loss(out, ids.to(out.device))
        raise ValueError(f"unknown loss {loss!r}")

    return fn


def make_optimizer(model: torch.nn.Module, lr: float, weight_decay: float) -> torch.optim.Optimizer:
    """AdamW; biases and LayerNorm weights (all 1-D parameters) get no weight decay."""
    decay = [p for p in model.parameters() if p.requires_grad and p.ndim >= 2]
    no_decay = [p for p in model.parameters() if p.requires_grad and p.ndim < 2]
    groups = [{"params": decay, "weight_decay": weight_decay}, {"params": no_decay, "weight_decay": 0.0}]
    return torch.optim.AdamW(groups, lr=lr)


def linear_warmup_decay(optimizer: torch.optim.Optimizer, warmup_steps: int, total_steps: int):
    """Linear warmup from 0 to the base lr, then linear decay to 0 at `total_steps`."""

    def factor(step: int) -> float:
        if warmup_steps > 0 and step < warmup_steps:
            return step / warmup_steps
        return max(0.0, (total_steps - step) / max(1, total_steps - warmup_steps))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, factor)


# --------------------------------------------------------------------------------------
# Inference
# --------------------------------------------------------------------------------------


@torch.inference_mode()
def predict(
    model: LengthRanker,
    ds: PromptDataset,
    collator: PadCollator,
    device: torch.device,
    amp_dtype: torch.dtype | None,
    batch_size: int,
    desc: str = "predict",
    progress: bool = True,
) -> tuple[np.ndarray, float]:
    """Scores for every item of `ds` (float64, aligned with ds order) and examples/s.

    Items are processed longest-first so that each batch holds prompts of similar length,
    which minimizes padding; scores are scattered back to the original order. For the
    bucket head the score is the expected bucket index.
    """
    was_training = model.training
    model.eval()
    order = np.argsort(-ds.n_tokens, kind="stable")
    outs = []
    synchronize(device)
    t0 = time.perf_counter()
    starts = range(0, len(ds), batch_size)
    for start in tqdm(starts, desc=desc, leave=False, disable=not progress, dynamic_ncols=True):
        batch = collator([ds[i] for i in order[start : start + batch_size]])
        with autocast_ctx(device, amp_dtype):
            out = model(batch["input_ids"].to(device), batch["attention_mask"].to(device))
        out = out.float()
        outs.append(lossmod.bucket_expected_score(out) if out.ndim == 2 else out)
    flat = torch.cat(outs).cpu().numpy().astype(np.float64) if outs else np.zeros(0)
    synchronize(device)
    elapsed = time.perf_counter() - t0
    scores = np.empty(len(ds), dtype=np.float64)
    scores[order] = flat
    model.train(was_training)
    return scores, (len(ds) / elapsed if elapsed > 0 else float("nan"))


@torch.inference_mode()
def bench_single_request(
    model: LengthRanker,
    ds: PromptDataset,
    device: torch.device,
    amp_dtype: torch.dtype | None,
    n: int = 200,
    warmup: int = 10,
    seed: int = 0,
) -> dict[str, float]:
    """Latency of one-prompt forward passes (host-to-device copy + forward + sync), in ms."""
    if n <= 0 or len(ds) == 0:
        return {}
    was_training = model.training
    model.eval()
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(ds), size=n + warmup, replace=len(ds) < n + warmup)
    times = []
    for k, i in enumerate(idx):
        ids = torch.from_numpy(ds[int(i)]["input_ids"].astype(np.int64))[None]
        synchronize(device)
        t0 = time.perf_counter()
        x = ids.to(device)
        with autocast_ctx(device, amp_dtype):
            model(x, torch.ones_like(x))
        synchronize(device)
        if k >= warmup:
            times.append((time.perf_counter() - t0) * 1e3)
    model.train(was_training)
    t = np.asarray(times)
    return {
        "infer_ms_per_request_bs1": float(np.median(t)),
        "infer_ms_per_request_bs1_p90": float(np.quantile(t, 0.9)),
        "bs1_mean_prompt_tokens": float(ds.n_tokens[idx[warmup:]].mean()),
    }


def write_predictions(df: pd.DataFrame, scores: np.ndarray, path: Path) -> None:
    out = df[PRED_COLUMNS[:-1]].copy()
    out["score"] = np.asarray(scores, dtype=np.float64)
    out.to_parquet(path, index=False)


# --------------------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------------------


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data_dir", default="data/processed")
    p.add_argument("--models", nargs="+", default=None, help="answering models to train on (default: all in train)")
    p.add_argument("--loss", required=True, choices=LOSSES)
    p.add_argument("--encoder", default="distilbert-base-uncased", help="Hub id or local directory")
    p.add_argument("--pooling", default="mean", choices=["mean", "cls"])
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--max_len", type=int, default=512, help="prompt truncation length (tokens)")
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--eval_batch_size", type=int, default=None, help="default: 2 x batch_size")
    p.add_argument("--lr", type=float, default=3e-5)
    p.add_argument("--weight_decay", type=float, default=0.01)
    p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--warmup_frac", type=float, default=0.06)
    p.add_argument("--grad_clip", type=float, default=1.0)
    p.add_argument("--max_steps", type=int, default=None, help="stop after this many optimizer steps")
    p.add_argument("--max_train", type=int, default=None, help="cap on training rows PER MODEL (seeded)")
    p.add_argument("--max_eval", type=int, default=None,
                   help="cap on val rows PER MODEL used for monitoring only; final predictions cover full val/test")
    p.add_argument("--condition_on_model", action="store_true", help='prefix "[model] " to the prompt')
    p.add_argument("--batch_by_model", default="auto", choices=["auto", "on", "off"],
                   help="single-model batches; auto = on for ranking losses with more than one model")
    p.add_argument("--n_buckets", type=int, default=10)
    p.add_argument("--bucket_mode", default="quantile", choices=["quantile", "uniform"])
    p.add_argument("--run_name", default=None)
    p.add_argument("--out_dir", default="results/preds", help="any writable path (e.g. a mounted Drive folder)")
    p.add_argument("--seed", type=int, default=0, help="init, batch order and dropout")
    p.add_argument("--data_seed", type=int, default=0, help="row subsampling (kept fixed across --seed values)")
    p.add_argument("--device", default="auto", help="auto | cuda | mps | cpu")
    p.add_argument("--precision", default="auto", choices=["auto", "fp32", "bf16", "fp16"])
    p.add_argument("--num_workers", type=int, default=0)
    p.add_argument("--log_every", type=int, default=50)
    p.add_argument("--eval_every_steps", type=int, default=None)
    p.add_argument("--bench_bs1", type=int, default=200, help="single-prompt latency passes (0 to skip)")
    p.add_argument("--save_model", action="store_true")
    p.add_argument("--no_progress", action="store_true", help="disable tqdm bars")
    return p.parse_args(argv)


def _fmt_eta(seconds: float) -> str:
    if not math.isfinite(seconds):
        return "?"
    seconds = int(max(0, seconds))
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    return f"{h:d}:{m:02d}:{s:02d}" if h else f"{m:02d}:{s:02d}"


def main(argv: Sequence[str] | None = None) -> dict:
    args = parse_args(argv)
    t_start = time.perf_counter()
    set_seed(args.seed)
    device = resolve_device(args.device)
    amp_dtype = resolve_amp_dtype(device, args.precision)
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    progress = not args.no_progress

    # ---- data -------------------------------------------------------------------------
    train_all = load_split(args.data_dir, "train")
    models = list(args.models) if args.models else sorted(train_all["model"].unique())
    missing = [m for m in models if m not in set(train_all["model"].unique())]
    if missing:
        raise SystemExit(f"[train] models not found in train split: {missing}")
    df_train = train_all[train_all["model"].isin(models)].reset_index(drop=True)
    del train_all
    df_train = df_train.iloc[subsample_positions(df_train["model"], args.max_train, args.data_seed)].reset_index(drop=True)
    df_val = load_split(args.data_dir, "val", models)
    df_test = load_split(args.data_dir, "test", models)
    mon_pos = subsample_positions(df_val["model"], args.max_eval, args.data_seed)

    run_name = args.run_name or f"{args.loss}_{'+'.join(models)}_s{args.seed}"
    run_dir = Path(args.out_dir).expanduser() / run_name
    run_dir.mkdir(parents=True, exist_ok=True)

    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.encoder)
    if tokenizer.pad_token_id is None:
        raise SystemExit("[train] tokenizer has no pad token")
    model_to_id = {m: i for i, m in enumerate(models)}
    t_tok = time.perf_counter()
    ds_kw = dict(tokenizer=tokenizer, max_len=args.max_len, condition_on_model=args.condition_on_model, model_to_id=model_to_id)
    train_ds = PromptDataset(df_train, **ds_kw)
    val_ds = PromptDataset(df_val, **ds_kw)
    test_ds = PromptDataset(df_test, **ds_kw)
    mon_ds = val_ds.subset(mon_pos)
    t_tok = time.perf_counter() - t_tok

    # ---- loss-specific targets ----------------------------------------------------------
    train_L = df_train["resp_len"].to_numpy(dtype=np.float64)
    log_L = np.log1p(train_L)
    target_mean, target_std = float(log_L.mean()), float(log_L.std() + 1e-8)
    bucket_edges = None
    n_outputs = 1
    if args.loss == "bucket":
        bucket_edges = lossmod.make_bucket_edges(train_L, args.n_buckets, args.bucket_mode)
        n_outputs = len(bucket_edges) + 1

    batch_by_model = args.batch_by_model == "on" or (
        args.batch_by_model == "auto" and args.loss in RANKING_LOSSES and len(models) > 1
    )
    min_batch = 2 if args.loss in RANKING_LOSSES else 1
    sampler = EpochBatchSampler(train_ds.group, args.batch_size, by_group=batch_by_model, seed=args.seed, min_batch=min_batch)
    collator = PadCollator(tokenizer.pad_token_id, pad_to_multiple_of=8 if device.type == "cuda" else None)
    loader = DataLoader(
        train_ds,
        batch_sampler=sampler,
        collate_fn=collator,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
        persistent_workers=args.num_workers > 0,
    )
    steps_per_epoch = len(sampler)
    total_steps = steps_per_epoch * args.epochs
    if args.max_steps is not None:
        total_steps = min(total_steps, args.max_steps)
    if total_steps <= 0:
        raise SystemExit("[train] no training steps (empty training set?)")
    warmup_steps = int(round(args.warmup_frac * total_steps))
    eval_bs = args.eval_batch_size or 2 * args.batch_size

    # ---- model ----------------------------------------------------------------------------
    model = LengthRanker(args.encoder, n_outputs=n_outputs, pooling=args.pooling, dropout=args.dropout).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    optimizer = make_optimizer(model, args.lr, args.weight_decay)
    scheduler = linear_warmup_decay(optimizer, warmup_steps, total_steps)
    scaler = torch.amp.GradScaler("cuda", enabled=amp_dtype == torch.float16)
    loss_fn = make_loss_fn(args.loss, target_mean, target_std, bucket_edges)
    precision_name = {None: "fp32", torch.bfloat16: "bf16", torch.float16: "fp16+GradScaler"}[amp_dtype]

    counts = df_train["model"].value_counts()
    print(f"[train] run={run_name} loss={args.loss} device={device.type} precision={precision_name}")
    print(f"[train] encoder={args.encoder} params={n_params / 1e6:.2f}M max_len={args.max_len} pooling={args.pooling}")
    print("[train] rows train/val/test = %d/%d/%d (monitor %d); per-model train: %s"
          % (len(train_ds), len(val_ds), len(test_ds), len(mon_ds), ", ".join(f"{m}={counts.get(m, 0)}" for m in models)))
    print(f"[train] tokenized in {t_tok:.1f}s; mean prompt tokens {train_ds.n_tokens.mean():.1f}, "
          f"truncated {(train_ds.n_tokens >= args.max_len).mean():.1%}")
    print(f"[train] batch={args.batch_size} batch_by_model={batch_by_model} steps/epoch={steps_per_epoch} "
          f"total_steps={total_steps} warmup={warmup_steps} lr={args.lr}")

    # ---- train ----------------------------------------------------------------------------
    train_log: list[dict] = []
    val_history: list[dict] = []
    step, n_ex, n_tok = 0, 0, 0
    train_time = 0.0
    running, running_n = torch.zeros((), device=device), 0
    non_blocking = device.type == "cuda"
    warnings.filterwarnings("ignore", message="Detected call of `lr_scheduler.step\\(\\)` before")

    def run_eval(at_step: int, pbar=None) -> None:
        scores, _ = predict(model, mon_ds, collator, device, amp_dtype, eval_bs, desc="val", progress=progress)
        met = _within_model_metrics(mon_ds.resp_len, scores, mon_ds.group)
        val_history.append({"step": at_step, "kendall_tau_b": met["kendall_tau_b"], "weighted_pairwise_acc": met["weighted_pairwise_acc"]})
        pd.DataFrame(val_history, columns=VAL_HISTORY_COLUMNS).to_csv(run_dir / "val_history.csv", index=False)
        msg = f"[val] step {at_step}: tau_b={met['kendall_tau_b']:.4f} wacc={met['weighted_pairwise_acc']:.4f}"
        (pbar.write if pbar is not None else print)(msg)
        empty_cache(device)

    model.train()
    done = False
    for epoch in range(args.epochs):
        if done:
            break
        sampler.set_epoch(epoch)
        epoch_steps = min(steps_per_epoch, total_steps - step)
        epoch_step0 = step
        pbar = tqdm(total=epoch_steps, desc=f"epoch {epoch + 1}/{args.epochs}", disable=not progress, dynamic_ncols=True)
        t_seg = time.perf_counter()
        for batch in loader:
            if step >= total_steps:
                break
            ids = batch["input_ids"].to(device, non_blocking=non_blocking)
            attn = batch["attention_mask"].to(device, non_blocking=non_blocking)
            with autocast_ctx(device, amp_dtype):
                out = model(ids, attn)
            loss = loss_fn(out.float(), batch)  # losses accumulate in float32
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)

            step += 1
            n_ex += len(batch["resp_len"])
            n_tok += int(batch["attention_mask"].sum())
            running = running + loss.detach()
            running_n += 1
            pbar.update(1)

            is_last = step >= total_steps or step - epoch_step0 >= epoch_steps
            if step % args.log_every == 0 or is_last:
                mean_loss = float((running / running_n).item())  # .item() synchronizes the device
                running, running_n = torch.zeros((), device=device), 0
                train_time += time.perf_counter() - t_seg
                t_seg = time.perf_counter()
                ex_s = n_ex / train_time if train_time > 0 else float("nan")
                eta = (epoch_steps - (step - epoch_step0)) * train_time / step
                lr_now = scheduler.get_last_lr()[0]
                train_log.append({"step": step, "epoch": round(step / steps_per_epoch, 4), "loss": mean_loss,
                                  "lr": lr_now, "elapsed_s": round(train_time, 3)})
                pd.DataFrame(train_log, columns=TRAIN_LOG_COLUMNS).to_csv(run_dir / "train_log.csv", index=False)
                pbar.set_postfix(OrderedDict(loss=f"{mean_loss:.4f}", lr=f"{lr_now:.2e}", ex_s=f"{ex_s:.1f}", epoch_eta=_fmt_eta(eta)))
            if args.eval_every_steps and step % args.eval_every_steps == 0 and step < total_steps:
                train_time += time.perf_counter() - t_seg
                run_eval(step, pbar)
                t_seg = time.perf_counter()
            if step >= total_steps:
                done = True
                break
        synchronize(device)
        train_time += time.perf_counter() - t_seg
        pbar.close()

    train_ex_s = n_ex / train_time if train_time > 0 else float("nan")
    print(f"[train] {step} steps, {n_ex} examples in {train_time:.1f}s: {train_ex_s:.1f} examples/s, "
          f"{n_tok / max(train_time, 1e-9):.0f} tokens/s")

    # ---- final predictions (end-of-training checkpoint, no test-set selection) -------------
    empty_cache(device)
    val_scores, _ = predict(model, val_ds, collator, device, amp_dtype, eval_bs, desc="val", progress=progress)
    test_scores, infer_ex_s = predict(model, test_ds, collator, device, amp_dtype, eval_bs, desc="test", progress=progress)
    mon_met = _within_model_metrics(mon_ds.resp_len, val_scores[mon_pos], mon_ds.group)
    val_history.append({"step": step, "kendall_tau_b": mon_met["kendall_tau_b"], "weighted_pairwise_acc": mon_met["weighted_pairwise_acc"]})
    pd.DataFrame(val_history, columns=VAL_HISTORY_COLUMNS).to_csv(run_dir / "val_history.csv", index=False)
    write_predictions(df_val, val_scores, run_dir / "val.parquet")
    write_predictions(df_test, test_scores, run_dir / "test.parquet")
    val_met = _within_model_metrics(val_ds.resp_len, val_scores, val_ds.group)
    test_met = _within_model_metrics(test_ds.resp_len, test_scores, test_ds.group)
    bench = bench_single_request(model, test_ds if len(test_ds) else val_ds, device, amp_dtype, n=args.bench_bs1, seed=args.data_seed)
    print(f"[train] val  tau_b={val_met['kendall_tau_b']:.4f} wacc={val_met['weighted_pairwise_acc']:.4f} (n={val_met['n']})")
    print(f"[train] test tau_b={test_met['kendall_tau_b']:.4f} wacc={test_met['weighted_pairwise_acc']:.4f} (n={test_met['n']})")
    print(f"[train] inference {infer_ex_s:.1f} examples/s (batch {eval_bs})"
          + (f"; single request median {bench['infer_ms_per_request_bs1']:.2f} ms" if bench else ""))

    if args.save_model:
        torch.save({"state_dict": model.state_dict(), "n_outputs": n_outputs, "pooling": args.pooling,
                    "encoder": args.encoder}, run_dir / "model.pt")

    import transformers

    meta = {
        "method": "length_ranker",
        "run_name": run_name,
        "loss": args.loss,
        "models": models,
        "args": vars(args),
        "train_time_s": round(train_time, 3),
        "total_time_s": round(time.perf_counter() - t_start, 3),
        "device": device.type,
        "device_name": torch.cuda.get_device_name(0) if device.type == "cuda" else platform.processor() or platform.machine(),
        "precision": precision_name,
        "train_examples_per_s": train_ex_s,
        "train_tokens_per_s": n_tok / train_time if train_time > 0 else float("nan"),
        "infer_examples_per_s": infer_ex_s,
        **bench,
        "steps": step,
        "steps_per_epoch": steps_per_epoch,
        "warmup_steps": warmup_steps,
        "eval_batch_size": eval_bs,
        "batch_by_model": batch_by_model,
        "n_train": len(train_ds),
        "n_val": len(val_ds),
        "n_test": len(test_ds),
        "n_val_monitor": len(mon_ds),
        "n_train_per_model": {m: int(counts.get(m, 0)) for m in models},
        "model_to_id": model_to_id,
        "n_outputs": n_outputs,
        "n_params": int(n_params),
        "target_log1p_mean": target_mean,
        "target_log1p_std": target_std,
        "bucket_edges": None if bucket_edges is None else [float(e) for e in bucket_edges],
        "bucket_score": "expected bucket index under softmax" if args.loss == "bucket" else None,
        "val_metrics": val_met,
        "test_metrics": test_met,
        "metric_aggregation": "within-model metrics, count-weighted mean over models",
        "versions": {"python": sys.version.split()[0], "torch": torch.__version__, "transformers": transformers.__version__},
    }
    with open(run_dir / "meta.json", "w") as f:
        json.dump(meta, f, indent=2, default=str)
    print(f"[train] wrote {run_dir}")
    return {"run_dir": str(run_dir), "meta": meta}


if __name__ == "__main__":
    main()
