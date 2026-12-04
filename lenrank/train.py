"""Fine-tune a DistilBERT response-length predictor (distribution head, regressor or ranker).

One run trains one predictor (per-model predictors are separate runs). The encoder scores a
prompt; higher score = longer predicted response; the scheduler serves the lowest score first.

Example:
    python -m lenrank.train --data_dir data/processed --models vicuna-13b \
        --loss dist --run_name db_dist --out_dir results/preds

Outputs in <out_dir>/<run_name>/:
    val.parquet, test.parquet   predictions on the FULL val and test splits of the selected
                                models (conversation_id, model, prompt_len, resp_len, score)
    meta.json                   method, loss, models, args, timing, device, throughput
    train_log.csv               step, epoch, loss, lr, elapsed_s
    val_history.csv             step, kendall_tau_b, weighted_pairwise_acc (monitoring subset)
    model.pt                    only with --save_model

TIE baseline (--loss tie; Zheng et al., arXiv:2604.00499): the head regresses the z-scored
parameters of a log-t distribution fitted to each training prompt's answers (lenrank.logt), so
the training split needs several answers per prompt. Its prediction files add prompt_hash,
censored, pred_logt_mu, pred_logt_sigma, pred_mean (the mean censored at --cap, = score) and
the same quantile columns as the distribution head; val_history.csv adds val_crps.

--select_best val_crps evaluates validation after every epoch, keeps the weights of the epoch
with the lowest validation CRPS and writes the predictions, model.pt and the final metrics from
those weights (meta.json records the choice under "selection"); --patience stops early.

The opt-in gaussian_censored and lognormal_censored heads use full token-density NLL
for completed responses and log survival at censored thresholds. Their saved scores and
quantiles describe lengths clipped to [1, cap]; selected checkpoints are always retained.

Distribution head (--loss dist): the head outputs probabilities over --n_bins length bins
(log-spaced finite bins over [1, --cap) plus an overflow bin, see lenrank.dist) trained with
a censored negative log-likelihood. Its prediction files add prompt_hash, censored and
pred_mean, pred_median, pred_q05, pred_q10, pred_q90, pred_q95 (tokens), with
score = pred_mean, and <split>_probs.npy holds the float32 [N, n_bins] probabilities in
the same row order. val_history.csv adds val_nll and val_crps.
Point regressors (--loss l1, SSJF-style L1 on length / train mean; --loss mse_log) add
prompt_hash, censored and pred_len (tokens); l1 runs also log val_crps. A `censored`
column in the data is used when present; otherwise rows with resp_len >= --cap are censored.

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
import tempfile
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

from lenrank import dist as distmod
from lenrank import gaussian
from lenrank import lognormal
from lenrank import logt
from lenrank import losses as lossmod
from lenrank.data.dataset import EpochBatchSampler, PadCollator, PromptDataset, load_split, subsample_positions
from lenrank.models.encoder import LengthRanker

LOSSES = ("mse_log", "pairwise", "pairwise_weighted", "listmle", "bucket", "l1", "dist", "gaussian", "tie",
          "lognormal", "gaussian_censored", "lognormal_censored")
CENSORED_HEADS = ("gaussian_censored", "lognormal_censored")
GAUSSIAN_HEADS = ("gaussian", "gaussian_censored")
LOGNORMAL_HEADS = ("lognormal", "lognormal_censored")
PARAMETRIC_HEADS = (*GAUSSIAN_HEADS, *LOGNORMAL_HEADS)
RANKING_LOSSES = ("pairwise", "pairwise_weighted", "listmle")
POINT_LOSSES = ("mse_log", "l1")  # prediction files carry pred_len (tokens)
PRED_COLUMNS = ["conversation_id", "model", "prompt_len", "resp_len", "score"]
TRAIN_LOG_COLUMNS = ["step", "epoch", "loss", "lr", "elapsed_s"]
VAL_HISTORY_COLUMNS = ["step", "kendall_tau_b", "weighted_pairwise_acc"]
DIST_PRED_COLUMNS = ["pred_mean", *distmod.DEFAULT_QUANTILES]


def val_history_columns(loss: str) -> list[str]:
    """Monitoring columns: ranking metrics, plus NLL / CRPS for the distribution and L1 heads."""
    extra = {"dist": ["val_nll", "val_crps"], "gaussian": ["val_nll", "val_crps"],
             "gaussian_censored": ["val_nll", "val_crps"], "lognormal_censored": ["val_nll", "val_crps"], "l1": ["val_crps"],
             "tie": ["val_crps"], "lognormal": ["val_nll", "val_crps"]}.get(loss, [])
    return VAL_HISTORY_COLUMNS + extra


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
    # Native bf16 needs compute capability >= 8.0 (Ampere). torch.cuda.is_bf16_supported() also
    # reports True for emulated bf16 on older GPUs such as the T4, which runs several times slower.
    return torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8 else torch.float16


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
    loss: str,
    target_mean: float,
    target_std: float,
    bucket_edges: np.ndarray | None,
    dist_edges: np.ndarray | None = None,
    censored: np.ndarray | None = None,
    l1_scale: float = 1.0,
    cap: float | None = None,
    gaussian_scale: float = 1.0,
    sigma_floor: float = 1e-3,
    tie_targets: torch.Tensor | None = None,
    lognormal_sigma_floor: float = lognormal.SIGMA_FLOOR,
) -> Callable[[torch.Tensor, dict], torch.Tensor]:
    """Return f(model_output, batch) -> scalar loss. Pairs stay within `batch['group']`.

    `censored` is a boolean array over the training rows, looked up with `batch['index']`.
    """
    cens_t = None if censored is None else torch.from_numpy(np.asarray(censored, dtype=bool))

    def fn(out: torch.Tensor, batch: dict) -> torch.Tensor:
        if loss == "dist":
            # Lengths and flags stay on the CPU: bins are assigned in float64 on the host.
            c = None if cens_t is None else cens_t[batch["index"]]
            return lossmod.dist_nll_loss(out, batch["resp_len"], c, dist_edges)
        if loss == "tie":  # regression onto the prompt's fitted log-t parameters (z-scored)
            return torch.nn.functional.mse_loss(out, tie_targets[batch["index"]].to(out.device))
        lengths = batch["resp_len"].to(out.device)
        if loss == "lognormal":
            return lognormal.nll_torch(out, lengths, lognormal_sigma_floor)
        if loss in CENSORED_HEADS:
            c = None if cens_t is None else cens_t[batch["index"]]
            if loss == "gaussian_censored":
                return gaussian.censored_nll_torch(out, lengths, gaussian_scale, sigma_floor, cap, c)
            return lognormal.censored_nll_torch(out, lengths, cap, c, lognormal_sigma_floor)
        if loss == "gaussian":
            return gaussian.nll_torch(out, lengths, gaussian_scale, sigma_floor)
        if loss == "l1":
            return lossmod.l1_loss(out, lengths, l1_scale, cap)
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


@torch.no_grad()
def init_head_bias(
    model: LengthRanker,
    loss: str,
    train_lengths: np.ndarray,
    censored: np.ndarray,
    dist_edges: np.ndarray | None,
    l1_scale: float,
    cap: float,
) -> None:
    """Start the output layer at the training prior instead of at zero.

    dist: bias = log of the (add-one smoothed) training bin frequencies, so the first step
    predicts the marginal length distribution rather than a uniform one over 64 bins.
    l1: bias = median training length / scale, the best constant under L1; a zero start
    would sit about one target unit away and L1 gradients have constant size, so a small
    fine-tuning learning rate would need many steps just to reach it. This follows the
    prior-probability initialization of Lin et al., "Focal Loss for Dense Object Detection",
    ICCV 2017 (Section 4.1).
    """
    bias = model.head.bias
    y = np.asarray(train_lengths, dtype=np.float64)
    if loss == "dist":
        b = distmod.bin_index(np.where(censored, np.minimum(y, cap), y), dist_edges)
        counts = np.bincount(b, minlength=len(dist_edges)).astype(np.float64)
        logp = np.log((counts + 1.0) / (counts.sum() + len(dist_edges)))
        bias.copy_(torch.as_tensor(logp - logp.mean(), dtype=bias.dtype, device=bias.device))
    elif loss == "l1":
        bias.fill_(float(np.median(np.minimum(y, cap))) / l1_scale)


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
    postprocess: Callable[[torch.Tensor], torch.Tensor] | None = None,
    out_dim: int | None = None,
) -> tuple[np.ndarray, float]:
    """Scores for every item of `ds` (float64, aligned with ds order) and examples/s.

    Items are processed longest-first so that each batch holds prompts of similar length,
    which minimizes padding; scores are scattered back to the original order. For the
    bucket head the score is the expected bucket index. `postprocess` maps the float32 head
    output to what is returned (e.g. softmax probabilities [N, out_dim] for the
    distribution head).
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
        if postprocess is not None:
            outs.append(postprocess(out))
        else:
            outs.append(lossmod.bucket_expected_score(out) if out.ndim == 2 else out)
    tail = () if out_dim is None else (out_dim,)
    flat = torch.cat(outs).cpu().numpy().astype(np.float64) if outs else np.zeros((0, *tail))
    synchronize(device)
    elapsed = time.perf_counter() - t0
    scores = np.empty((len(ds), *flat.shape[1:]), dtype=np.float64)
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


def write_predictions(df: pd.DataFrame, scores: np.ndarray, path: Path, extra: dict | None = None) -> None:
    """Prediction file: the base schema, then any `extra` columns in the given order."""
    out = df[PRED_COLUMNS[:-1]].copy()
    out["score"] = np.asarray(scores, dtype=np.float64)
    for name, col in (extra or {}).items():
        out[name] = col
    out.to_parquet(path, index=False)


def save_epoch_model(path: Path, payload: dict) -> None:
    """Publish an epoch model without replacing an existing, different snapshot."""
    def verify_existing() -> None:
        existing = torch.load(path, map_location="cpu", weights_only=True)
        if (existing.keys() != payload.keys()
                or any(existing[key] != payload[key] for key in payload if key != "state_dict")
                or existing["state_dict"].keys() != payload["state_dict"].keys()
                or any(not torch.equal(existing["state_dict"][key], value.detach().cpu())
                       for key, value in payload["state_dict"].items())):
            raise FileExistsError(f"epoch model differs from existing snapshot: {path}")

    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        verify_existing()
        return
    fd, temp_name = tempfile.mkstemp(prefix="model-", suffix=".tmp", dir=path.parent)
    os.close(fd)
    try:
        torch.save(payload, temp_name)
        try:
            os.link(temp_name, path)
        except FileExistsError:
            verify_existing()
    finally:
        os.unlink(temp_name)


# --------------------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------------------


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data_dir", default="data/processed")
    p.add_argument("--models", nargs="+", default=None, help="answering models to train on (default: all in train)")
    p.add_argument("--loss", required=True, choices=LOSSES)
    p.add_argument("--encoder", default="distilbert-base-uncased", help="Hub id or local directory")
    p.add_argument("--encoder_revision", default=None, help="optional Hugging Face model and tokenizer revision")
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
    p.add_argument("--n_bins", type=int, default=64,
                   help="dist: number of length bins, including the overflow bin [cap, inf)")
    p.add_argument("--cap", type=float, default=2048,
                   help="generation cap: censored likelihoods, capped predictions and CRPS range")
    p.add_argument("--head_bias_init", default="prior", choices=["prior", "zero"],
                   help="dist / l1: start the head bias at the training prior (log bin frequencies / median)")
    p.add_argument("--run_name", default=None)
    p.add_argument("--out_dir", default="results/preds", help="any writable path (e.g. a mounted Drive folder)")
    p.add_argument("--seed", type=int, default=0, help="init, batch order and dropout")
    p.add_argument("--data_seed", type=int, default=0, help="row subsampling (kept fixed across --seed values)")
    p.add_argument("--device", default="auto", help="auto | cuda | mps | cpu")
    p.add_argument("--precision", default="auto", choices=["auto", "fp32", "bf16", "fp16"])
    p.add_argument("--num_workers", type=int, default=0)
    p.add_argument("--log_every", type=int, default=50)
    p.add_argument("--eval_every_steps", type=int, default=None)
    p.add_argument("--eval_every_epoch", action="store_true", help="evaluate validation at each complete epoch")
    p.add_argument("--select_best", default="none", choices=["none", "val_crps"],
                   help="val_crps: keep the weights of the complete epoch with the lowest validation CRPS and write "
                        "the final predictions from them (distributional heads and l1; implies --eval_every_epoch)")
    p.add_argument("--patience", type=int, default=None,
                   help="with --select_best: stop once this many epochs in a row have not improved validation CRPS")
    p.add_argument("--bench_bs1", type=int, default=200, help="single-prompt latency passes (0 to skip)")
    p.add_argument("--save_model", action="store_true")
    p.add_argument("--validation_only", action="store_true", help="do not load or evaluate the test split")
    p.add_argument("--gaussian_sigma_floor", type=float, default=1e-3,
                   help="minimum standard deviation in training-scale units")
    p.add_argument("--lognormal_sigma_floor", type=float, default=lognormal.SIGMA_FLOOR,
                   help="minimum log-normal standard deviation in log-token units")
    p.add_argument("--lognormal_eval_policy", choices=lognormal.EVALUATION_POLICIES, default=lognormal.POLICY,
                   help="uncensored lognormal evaluation policy; censored heads always use cap-aware evaluation")
    p.add_argument("--no_progress", action="store_true", help="disable tqdm bars")
    return p.parse_args(argv)


def _fmt_eta(seconds: float) -> str:
    if not math.isfinite(seconds):
        return "?"
    seconds = int(max(0, seconds))
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    return f"{h:d}:{m:02d}:{s:02d}" if h else f"{m:02d}:{s:02d}"


def main(argv: Sequence[str] | None = None, on_epoch_complete: Callable[[int], bool | None] | None = None,
         checkpoint_path: Path | None = None, resume: bool = False) -> dict:
    if resume and checkpoint_path is None:
        raise ValueError("resuming requires a checkpoint path")
    args = parse_args(argv)
    if args.loss != "lognormal" and args.lognormal_eval_policy != lognormal.POLICY:
        raise ValueError("--lognormal_eval_policy applies only to --loss lognormal")
    evaluation_policy = args.lognormal_eval_policy if args.loss == "lognormal" else lognormal.CAP_POLICY
    if args.select_best != "none":
        if "val_crps" not in val_history_columns(args.loss):
            raise SystemExit(f"[train] --select_best {args.select_best} needs a head that logs val_crps, not {args.loss}")
        if args.max_eval is not None:
            raise SystemExit("[train] --select_best scores the full validation split; drop --max_eval")
        args.eval_every_epoch = True
    if args.patience is not None and (args.select_best == "none" or args.patience < 1):
        raise SystemExit("[train] --patience needs --select_best and a value of at least 1")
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
    df_test = df_val.iloc[:0].copy() if args.validation_only else load_split(args.data_dir, "test", models)
    mon_pos = subsample_positions(df_val["model"], args.max_eval, args.data_seed)

    # Censoring: an explicit `censored` column (generated data) when present, else resp_len >= cap.
    cap = float(args.cap)

    def censored_of(df: pd.DataFrame) -> np.ndarray:
        col = df["censored"].to_numpy() if "censored" in df.columns else None
        if args.loss in CENSORED_HEADS:
            return gaussian.observations(df["resp_len"].to_numpy(), cap, col)[1]
        return distmod.censored_flags(df["resp_len"].to_numpy(), cap, col)

    cens_train, cens_val, cens_test = censored_of(df_train), censored_of(df_val), censored_of(df_test)
    if args.loss == "lognormal":
        for split, frame in (("train", df_train), ("val", df_val), ("test", df_test)):
            lengths = frame["resp_len"].to_numpy(np.float64)
            if not np.isfinite(lengths).all() or np.any(lengths <= 0):
                raise ValueError(f"{split}: lognormal lengths must be finite and positive")
    input_hashes = None
    if args.loss in CENSORED_HEADS:
        from lenrank.gen.prepare_experiment import _sha256
        input_hashes = {split: _sha256(Path(args.data_dir) / f"{split}.parquet")
                        for split in ("train", "val", "test") if (Path(args.data_dir) / f"{split}.parquet").exists()}

    run_name = args.run_name or f"{args.loss}_{'+'.join(models)}_s{args.seed}"
    run_dir = Path(args.out_dir).expanduser() / run_name
    run_dir.mkdir(parents=True, exist_ok=True)

    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.encoder, revision=args.encoder_revision)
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
    dist_edges = None
    l1_scale = 1.0
    if args.loss == "dist":
        dist_edges = distmod.make_log_bins(cap, args.n_bins)
        n_outputs = len(dist_edges)
    gaussian_scale = max(float(train_L.mean()), 1.0)
    if args.gaussian_sigma_floor <= 0 or not math.isfinite(args.gaussian_sigma_floor):
        raise ValueError("gaussian_sigma_floor must be finite and positive")
    if not math.isfinite(args.lognormal_sigma_floor) or args.lognormal_sigma_floor <= 0:
        raise ValueError("lognormal_sigma_floor must be finite and positive")
    if args.loss in PARAMETRIC_HEADS:
        n_outputs = 2
    if args.loss == "l1":
        l1_scale = float(np.minimum(train_L, cap).mean())
    tie_stats, tie_targets = None, None
    if args.loss == "tie":
        # TIE (Zheng et al., arXiv:2604.00499): fit a log-t to each training prompt's answers and
        # regress the z-scored mu and log(1 + sigma); every row carries its prompt's targets.
        if "prompt_hash" not in df_train.columns:
            raise SystemExit("[train] --loss tie needs a prompt_hash column to group a prompt's answers")
        codes = pd.factorize(df_train["prompt_hash"])[0]
        fit_mu, fit_sigma = logt.fit_groups(train_L, codes)
        fit_s = np.log1p(fit_sigma)
        tie_stats = {"nu": logt.NU, "mu_mean": float(fit_mu.mean()), "mu_std": float(fit_mu.std() + 1e-8),
                     "s_mean": float(fit_s.mean()), "s_std": float(fit_s.std() + 1e-8),
                     "n_prompts": int(fit_mu.size), "answers_per_prompt": float(len(codes) / fit_mu.size),
                     "share_at_sigma_min": float((fit_sigma <= logt.SIGMA_MIN).mean())}
        tie_targets = torch.from_numpy(np.stack([(fit_mu[codes] - tie_stats["mu_mean"]) / tie_stats["mu_std"],
                                                 (fit_s[codes] - tie_stats["s_mean"]) / tie_stats["s_std"]], axis=1)).float()
        n_outputs = 2
    postprocess = (lambda o: torch.softmax(o, dim=-1)) if args.loss == "dist" else None
    if args.loss == "tie":
        postprocess = lambda o: logt.parameters(o, tie_stats)
    if args.loss in GAUSSIAN_HEADS:
        postprocess = lambda o: gaussian.parameters(o, gaussian_scale, args.gaussian_sigma_floor)
    if args.loss in LOGNORMAL_HEADS:
        postprocess = lambda o: lognormal.parameters(o, args.lognormal_sigma_floor)
    out_dim = n_outputs if args.loss in ("dist", "tie", *PARAMETRIC_HEADS) else None
    hist_cols = val_history_columns(args.loss)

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
    model = LengthRanker(args.encoder, n_outputs=n_outputs, pooling=args.pooling, dropout=args.dropout,
                         revision=args.encoder_revision).to(device)
    encoder_revision = getattr(model.encoder.config, "_commit_hash", None)
    bias_init = args.head_bias_init == "prior" and args.loss in ("dist", "l1")
    if bias_init:
        init_head_bias(model, args.loss, train_L, cens_train, dist_edges, l1_scale, cap)
    lognormal_prior = None
    if args.loss in LOGNORMAL_HEADS:
        log_lengths = np.log(np.clip(train_L, 1, cap)) if args.loss in CENSORED_HEADS else np.log(train_L)
        lognormal_prior = {"mu": float(log_lengths.mean()), "sigma": float(log_lengths.std())}
    if args.loss in PARAMETRIC_HEADS and args.head_bias_init == "prior":
        prior = log_lengths if args.loss in LOGNORMAL_HEADS else train_L
        scale = 1.0 if args.loss in LOGNORMAL_HEADS else gaussian_scale
        floor = args.lognormal_sigma_floor if args.loss in LOGNORMAL_HEADS else args.gaussian_sigma_floor
        sigma0 = max(float(prior.std()) / scale - floor, 1e-4)
        with torch.no_grad():
            model.head.bias[0] = float(prior.mean()) / scale
            model.head.bias[1] = sigma0 + math.log(-math.expm1(-sigma0))
        bias_init = True
    n_params = sum(p.numel() for p in model.parameters())
    optimizer = make_optimizer(model, args.lr, args.weight_decay)
    scheduler = linear_warmup_decay(optimizer, warmup_steps, total_steps)
    scaler = torch.amp.GradScaler("cuda", enabled=amp_dtype == torch.float16)
    loss_fn = make_loss_fn(args.loss, target_mean, target_std, bucket_edges,
                           dist_edges=dist_edges, censored=cens_train, l1_scale=l1_scale, cap=cap,
                           gaussian_scale=gaussian_scale, sigma_floor=args.gaussian_sigma_floor,
                           tie_targets=tie_targets, lognormal_sigma_floor=args.lognormal_sigma_floor)
    precision_name = {None: "fp32", torch.bfloat16: "bf16", torch.float16: "fp16+GradScaler"}[amp_dtype]

    def model_payload() -> dict:
        return {"state_dict": model.state_dict(), "n_outputs": n_outputs, "pooling": args.pooling,
                "encoder": args.encoder, "loss": args.loss, "cap": cap,
                "dist_edges": None if dist_edges is None else dist_edges.tolist(), "l1_scale": l1_scale,
                "target_log1p_mean": target_mean, "target_log1p_std": target_std,
                "dropout": args.dropout, "max_len": args.max_len, "condition_on_model": args.condition_on_model,
                "models": models, "encoder_revision": encoder_revision, "gaussian_scale": gaussian_scale,
                "gaussian_sigma_floor": args.gaussian_sigma_floor, "tie": tie_stats,
                "lognormal_sigma_floor": args.lognormal_sigma_floor,
                "evaluation_policy": evaluation_policy, "lognormal_prior": lognormal_prior,
                "lognormal_nll": lognormal.NLL_CONVENTION if args.loss == "lognormal" else None,
                "lognormal_basis_revision": lognormal.BASIS_REVISION if args.loss in LOGNORMAL_HEADS else None,
                "objective": "right-censored full token density/survival NLL" if args.loss in CENSORED_HEADS else None,
                "parameter_units": ("log tokens" if args.loss in LOGNORMAL_HEADS else "tokens")
                if args.loss in PARAMETRIC_HEADS else None,
                "data_sha256": input_hashes}

    counts = df_train["model"].value_counts()
    print(f"[train] run={run_name} loss={args.loss} device={device.type} precision={precision_name} "
          f"evaluation_policy={evaluation_policy}")
    print(f"[train] encoder={args.encoder} params={n_params / 1e6:.2f}M max_len={args.max_len} pooling={args.pooling}")
    print("[train] rows train/val/test = %d/%d/%d (monitor %d); per-model train: %s"
          % (len(train_ds), len(val_ds), len(test_ds), len(mon_ds), ", ".join(f"{m}={counts.get(m, 0)}" for m in models)))
    print(f"[train] tokenized in {t_tok:.1f}s; mean prompt tokens {train_ds.n_tokens.mean():.1f}, "
          f"truncated {(train_ds.n_tokens >= args.max_len).mean():.1%}")
    print(f"[train] batch={args.batch_size} batch_by_model={batch_by_model} steps/epoch={steps_per_epoch} "
          f"total_steps={total_steps} warmup={warmup_steps} lr={args.lr}")
    if args.loss in ("dist", "l1"):
        src = "censored column" if "censored" in df_train.columns else f"resp_len >= {cap:g}"
        print(f"[train] cap={cap:g} censored ({src}): train {cens_train.mean():.2%}, val {cens_val.mean():.2%}, "
              f"test {cens_test.mean():.2%}" + (f"; bins={n_outputs}" if args.loss == "dist" else f"; l1_scale={l1_scale:.1f}")
              + f"; head bias init={'prior' if bias_init else 'zero'}")

    # ---- train ----------------------------------------------------------------------------
    train_log: list[dict] = []
    val_history: list[dict] = []
    step, n_ex, n_tok = 0, 0, 0
    train_time = 0.0
    start_epoch = 0
    best = {"value": math.inf, "epoch": 0, "step": 0, "state": None}  # lowest validation CRPS so far
    if resume:
        checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
        if (checkpoint["args"] != vars(args) or checkpoint["steps_per_epoch"] != steps_per_epoch
                or checkpoint["total_steps"] != total_steps or checkpoint["device"] != device.type
                or checkpoint["torch_version"] != str(torch.__version__)):
            raise ValueError("training checkpoint is incompatible with this configuration or runtime")
        start_epoch = checkpoint["epoch"]
        if not 0 < start_epoch <= args.epochs or checkpoint["step"] != start_epoch * steps_per_epoch:
            raise ValueError("training checkpoint is not a complete epoch")
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        scheduler.load_state_dict(checkpoint["scheduler"])
        scaler.load_state_dict(checkpoint["scaler"])
        step, n_ex, n_tok = checkpoint["step"], checkpoint["n_ex"], checkpoint["n_tok"]
        train_time = checkpoint["train_time"]
        train_log, val_history = checkpoint["train_log"], checkpoint["val_history"]
        best = checkpoint.get("best", best)
        pd.DataFrame(train_log, columns=TRAIN_LOG_COLUMNS).to_csv(run_dir / "train_log.csv", index=False)
        if val_history:
            pd.DataFrame(val_history, columns=hist_cols).to_csv(run_dir / "val_history.csv", index=False)
        random.setstate(checkpoint["python_rng"])
        np.random.set_state(checkpoint["numpy_rng"])
        torch.set_rng_state(checkpoint["torch_rng"].cpu())
        if device.type == "cuda":
            torch.cuda.set_rng_state_all([state.cpu() for state in checkpoint["cuda_rng"]])
    running, running_n = torch.zeros((), device=device), 0
    non_blocking = device.type == "cuda"
    warnings.filterwarnings("ignore", message="Detected call of `lr_scheduler.step\\(\\)` before")

    def point_len(out: np.ndarray) -> np.ndarray:
        """Point prediction in tokens for the regression heads."""
        if args.loss == "l1":
            return out * l1_scale
        return np.expm1(out * target_std + target_mean)  # mse_log: invert the standardized log1p target

    def to_scores(out: np.ndarray) -> np.ndarray:
        if args.loss == "lognormal":
            return lognormal.mean(out[:, 0], out[:, 1])
        if args.loss in GAUSSIAN_HEADS:
            return gaussian.capped_mean(out[:, 0], out[:, 1], cap)
        if args.loss == "lognormal_censored":
            return lognormal.capped_mean(out[:, 0], out[:, 1], cap)
        if args.loss == "tie":
            return logt.censored_mean(out[:, 0], out[:, 1], cap)
        return distmod.mean_length(out, dist_edges) if args.loss == "dist" else out

    def prob_metrics(out: np.ndarray, y: np.ndarray, cens: np.ndarray, full: bool = False) -> dict:
        """NLL / CRPS (and coverage when `full`) where the head defines them."""
        if args.loss == "lognormal":
            mu, sigma = out[:, 0], out[:, 1]
            eval_cap = cap if evaluation_policy == lognormal.CAP_POLICY else None
            m = {"nll": lognormal.nll(mu, sigma, y),
                 "crps": float(lognormal.crps(mu, sigma, y, cap=eval_cap, censored=cens).mean())}
            if full:
                cov = lognormal.coverage(mu, sigma, y, [0.5, 0.9], cap=eval_cap, censored=cens)
                m.update(coverage_50=float(cov[0]), coverage_90=float(cov[1]))
            return m
        if args.loss == "dist":
            m = {"nll": distmod.censored_nll(out, y, dist_edges, cens), "crps": distmod.crps(out, y, dist_edges, cap, cens)}
            if full:
                cov = distmod.coverage(out, y, dist_edges, cap, cens, level=[0.5, 0.9])
                m.update(coverage_50=float(cov[0]), coverage_90=float(cov[1]))
            return m
        if args.loss in PARAMETRIC_HEADS:
            if args.loss in CENSORED_HEADS:
                y, cens = gaussian.observations(y, cap, cens)
            mu, sigma = out[:, 0], out[:, 1]
            distribution = lognormal if args.loss == "lognormal_censored" else gaussian
            nll = (gaussian.nll(mu, sigma, y) if args.loss == "gaussian"
                   else distribution.censored_nll(mu, sigma, y, cap, cens))
            m = {"nll": nll, "crps": float(distribution.crps(mu, sigma, y, cap, cens).mean())}
            if full:
                cov = (lognormal.coverage(mu, sigma, y, [0.5, 0.9], cap=cap, censored=cens)
                       if args.loss == "lognormal_censored" else gaussian.coverage(mu, sigma, y, cap, cens, [0.5, 0.9]))
                m.update(coverage_50=float(cov[0]), coverage_90=float(cov[1]))
            return m
        if args.loss == "tie":
            m = {"crps": float(logt.crps(out[:, 0], out[:, 1], y, cap, cens).mean())}
            if full:
                cov = logt.coverage(out[:, 0], out[:, 1], y, cap, cens, [0.5, 0.9])
                m.update(coverage_50=float(cov[0]), coverage_90=float(cov[1]))
            return m
        if args.loss in POINT_LOSSES and (full or args.loss == "l1"):
            return {"crps": distmod.crps(point_len(out), y, None, cap, cens)}
        return {}

    def record_val(at_step: int, out: np.ndarray, pbar=None, verbose: bool = True) -> None:
        y_mon = mon_ds.resp_len.astype(np.float64)
        met = _within_model_metrics(y_mon, to_scores(out), mon_ds.group)
        row = {"step": at_step, "kendall_tau_b": met["kendall_tau_b"], "weighted_pairwise_acc": met["weighted_pairwise_acc"]}
        pm = prob_metrics(out, y_mon, cens_val[mon_pos])
        if "val_nll" in hist_cols:
            row["val_nll"] = pm["nll"]
        if "val_crps" in hist_cols:
            row["val_crps"] = pm["crps"]
        val_history.append(row)
        pd.DataFrame(val_history, columns=hist_cols).to_csv(run_dir / "val_history.csv", index=False)
        if verbose:
            msg = f"[val] step {at_step}: tau_b={met['kendall_tau_b']:.4f} wacc={met['weighted_pairwise_acc']:.4f}"
            msg += "".join(f" {k}={pm[k]:.4f}" for k in ("nll", "crps") if k in pm)
            (pbar.write if pbar is not None else print)(msg)

    def run_eval(at_step: int, pbar=None) -> None:
        out, _ = predict(model, mon_ds, collator, device, amp_dtype, eval_bs, desc="val", progress=progress,
                         postprocess=postprocess, out_dim=out_dim)
        record_val(at_step, out, pbar)
        empty_cache(device)

    model.train()
    done = False
    stopped_early = False
    for epoch in range(start_epoch, args.epochs):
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
            if not torch.isfinite(loss):
                raise RuntimeError(f"non-finite {args.loss} loss at step {step}")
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
        if step - epoch_step0 == steps_per_epoch:
            if args.eval_every_epoch and (not val_history or val_history[-1]["step"] != step):
                run_eval(step)
            if args.loss in ("gaussian", "lognormal"):
                save_epoch_model(run_dir / "epochs" / f"epoch-{epoch + 1:04d}" / "model.pt",
                                 {**model_payload(), "epoch": epoch + 1, "step": step})
            if args.select_best != "none":
                value = float(val_history[-1]["val_crps"])
                if not math.isfinite(value):
                    raise FloatingPointError(f"nonfinite validation CRPS after epoch {epoch + 1}")
                if value < best["value"]:
                    best = {"value": value, "epoch": epoch + 1, "step": step,
                            "state": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}}
            if checkpoint_path is not None:
                checkpoint = {
                    "args": vars(args), "steps_per_epoch": steps_per_epoch, "total_steps": total_steps,
                    "device": device.type, "torch_version": str(torch.__version__), "epoch": epoch + 1,
                    "step": step, "n_ex": n_ex, "n_tok": n_tok, "train_time": train_time,
                    "train_log": train_log, "val_history": val_history, "model": model.state_dict(),
                    "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
                    "scaler": scaler.state_dict(), "python_rng": random.getstate(),
                    "numpy_rng": np.random.get_state(), "torch_rng": torch.get_rng_state(),
                    "cuda_rng": torch.cuda.get_rng_state_all() if device.type == "cuda" else None,
                    "best": best,
                }
                temp_checkpoint = checkpoint_path.with_name(checkpoint_path.name + ".tmp")
                torch.save(checkpoint, temp_checkpoint)
                os.replace(temp_checkpoint, checkpoint_path)
            if on_epoch_complete is not None and on_epoch_complete(epoch + 1):
                stopped_early = step < total_steps
                break
            if args.patience is not None and epoch + 1 - best["epoch"] >= args.patience:
                print(f"[train] no validation CRPS improvement for {args.patience} epochs; stopping after epoch {epoch + 1}")
                stopped_early = step < total_steps
                break

    train_ex_s = n_ex / train_time if train_time > 0 else float("nan")
    print(f"[train] {step} steps, {n_ex} examples in {train_time:.1f}s: {train_ex_s:.1f} examples/s, "
          f"{n_tok / max(train_time, 1e-9):.0f} tokens/s")

    # ---- final predictions: the end-of-training weights, or with --select_best the epoch with
    # the lowest validation CRPS. The test split is never used to choose anything. ---------
    selected = best["state"] is not None
    if selected:
        model.load_state_dict(best["state"])
        print(f"[train] selected epoch {best['epoch']} (step {best['step']}, val CRPS {best['value']:.4f})")
    empty_cache(device)
    pred_kw = dict(postprocess=postprocess, out_dim=out_dim, progress=progress)
    val_out, val_infer_ex_s = predict(model, val_ds, collator, device, amp_dtype, eval_bs, desc="val", **pred_kw)
    if args.validation_only:
        test_out = np.empty((0, out_dim), dtype=np.float64) if out_dim else np.empty(0, dtype=np.float64)
        infer_ex_s = val_infer_ex_s
    else:
        test_out, infer_ex_s = predict(model, test_ds, collator, device, amp_dtype, eval_bs, desc="test", **pred_kw)
    if not selected and (not val_history or val_history[-1]["step"] != step):
        record_val(step, val_out[mon_pos], verbose=False)

    def prediction_columns(out: np.ndarray, df: pd.DataFrame, cens: np.ndarray) -> tuple[np.ndarray, dict]:
        """score plus the extra prediction-file columns of the distribution and point heads."""
        scores = to_scores(out)
        if args.loss not in ("dist", "tie", *PARAMETRIC_HEADS) and args.loss not in POINT_LOSSES:
            return scores, {}
        extra = {"prompt_hash": df["prompt_hash"].to_numpy()} if "prompt_hash" in df.columns else {}
        extra["censored"] = cens
        if args.loss in GAUSSIAN_HEADS:
            extra["pred_mean"] = out[:, 0]
            extra["pred_sigma"] = out[:, 1]
            extra["pred_capped_mean"] = scores
            q = gaussian.quantiles(out[:, 0], out[:, 1], list(distmod.DEFAULT_QUANTILES.values()))
            if args.loss == "gaussian_censored":
                q = np.clip(q, 1, cap)
            extra.update({name: q[:, j] for j, name in enumerate(distmod.DEFAULT_QUANTILES)})
            if "sample_idx" in df.columns:
                extra["sample_idx"] = df["sample_idx"].to_numpy()
        elif args.loss in LOGNORMAL_HEADS:
            extra.update(lognormal.prediction_columns(out[:, 0], out[:, 1],
                                                     cap if args.loss == "lognormal_censored" else None))
            if "sample_idx" in df.columns:
                extra["sample_idx"] = df["sample_idx"].to_numpy()
        elif args.loss == "tie":
            extra["pred_logt_mu"] = out[:, 0]
            extra["pred_logt_sigma"] = out[:, 1]
            extra["pred_mean"] = scores
            q = np.clip(logt.quantiles(out[:, 0], out[:, 1], list(distmod.DEFAULT_QUANTILES.values())), 1.0, cap)
            extra.update({name: q[:, j] for j, name in enumerate(distmod.DEFAULT_QUANTILES)})
        elif args.loss == "dist":
            Q = distmod.quantiles(out, dist_edges, list(distmod.DEFAULT_QUANTILES.values()))
            extra["pred_mean"] = scores
            extra.update({name: Q[:, j] for j, name in enumerate(distmod.DEFAULT_QUANTILES)})
        else:
            extra["pred_len"] = point_len(out)
        return scores, extra

    val_scores, val_extra = prediction_columns(val_out, df_val, cens_val)
    test_scores, test_extra = prediction_columns(test_out, df_test, cens_test)
    write_predictions(df_val, val_scores, run_dir / "val.parquet", val_extra)
    if not args.validation_only:
        write_predictions(df_test, test_scores, run_dir / "test.parquet", test_extra)
    if args.loss == "dist":
        np.save(run_dir / "val_probs.npy", val_out.astype(np.float32))
        if not args.validation_only:
            np.save(run_dir / "test_probs.npy", test_out.astype(np.float32))
    val_met = _within_model_metrics(val_ds.resp_len, val_scores, val_ds.group)
    test_met = _within_model_metrics(test_ds.resp_len, test_scores, test_ds.group)
    val_pm = prob_metrics(val_out, val_ds.resp_len.astype(np.float64), cens_val, full=True)
    test_pm = {} if args.validation_only else prob_metrics(test_out, test_ds.resp_len.astype(np.float64), cens_test, full=True)
    bench = bench_single_request(model, test_ds if len(test_ds) else val_ds, device, amp_dtype, n=args.bench_bs1, seed=args.data_seed)
    print(f"[train] val  tau_b={val_met['kendall_tau_b']:.4f} wacc={val_met['weighted_pairwise_acc']:.4f} (n={val_met['n']})")
    if not args.validation_only:
        print(f"[train] test tau_b={test_met['kendall_tau_b']:.4f} wacc={test_met['weighted_pairwise_acc']:.4f} (n={test_met['n']})")
    for name, pm in (("val ", val_pm), ("test", test_pm)):
        if pm:
            support = "(0, infinity)" if evaluation_policy == lognormal.POLICY else f"[1, {cap:g}]"
            print(f"[train] {name} " + " ".join(f"{k}={v:.4f}" for k, v in pm.items()) + f" (over all rows, CRPS on {support})")
    print(f"[train] inference {infer_ex_s:.1f} examples/s (batch {eval_bs})"
          + (f"; single request median {bench['infer_ms_per_request_bs1']:.2f} ms" if bench else ""))

    if args.save_model or args.loss in CENSORED_HEADS:
        torch.save(model_payload(), run_dir / "model.pt")

    import transformers
    from importlib.metadata import version

    meta = {
        "method": "length_ranker",
        "run_name": run_name,
        "loss": args.loss,
        "models": models,
        "encoder_revision": encoder_revision,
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
        "stopped_early": stopped_early,
        "selection": ({"criterion": args.select_best, "selected_epoch": best["epoch"], "selected_step": best["step"],
                       "val_crps": best["value"], "patience": args.patience,
                       "epochs_run": round(step / steps_per_epoch, 4)} if selected else None),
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
        "cap": cap,
        "n_bins": None if dist_edges is None else len(dist_edges),
        "dist_edges": None if dist_edges is None else [float(e) for e in dist_edges],
        "gaussian_scale": gaussian_scale if args.loss in GAUSSIAN_HEADS else None,
        "gaussian_sigma_floor": args.gaussian_sigma_floor if args.loss in GAUSSIAN_HEADS else None,
        "gaussian_nll": "log(sigma) + 0.5*((y-mean)/sigma)^2; no constant; uncensored" if args.loss == "gaussian" else None,
        "lognormal_sigma_floor": args.lognormal_sigma_floor if args.loss in LOGNORMAL_HEADS else None,
        "lognormal_prior": lognormal_prior,
        "lognormal_nll": lognormal.NLL_CONVENTION if args.loss == "lognormal" else None,
        "lognormal_basis_revision": lognormal.BASIS_REVISION if args.loss in LOGNORMAL_HEADS else None,
        "evaluation_policy": evaluation_policy,
        "objective": "right-censored full token density/survival NLL" if args.loss in CENSORED_HEADS else None,
        "parameter_units": ("log tokens" if args.loss in LOGNORMAL_HEADS else "tokens")
        if args.loss in PARAMETRIC_HEADS else None,
        "data_sha256": input_hashes,
        "dist_score": "predicted mean length (geometric bin midpoints; overflow bin at the cap, a lower bound)"
        if args.loss == "dist" else None,
        "l1_scale": l1_scale if args.loss == "l1" else None,
        "tie": tie_stats,
        "pred_len": {"l1": "score * l1_scale (tokens)",
                     "mse_log": "expm1(score * target_log1p_std + target_log1p_mean) (tokens)"}.get(args.loss),
        "head_bias_init": "prior" if bias_init else "zero",
        "censoring": ("uncensored log-normal likelihood; cap flags used only for evaluation"
                     if args.loss == "lognormal" and evaluation_policy == lognormal.CAP_POLICY
                     else "exact observations; cap and censor flags are provenance only" if args.loss == "lognormal"
                     else "uncensored Gaussian likelihood; cap flags used only for evaluation" if args.loss == "gaussian"
                      else ("censored column OR resp_len >= cap" if "censored" in df_train.columns else "resp_len >= cap")),
        "censored_share": {"train": float(cens_train.mean()), "val": float(cens_val.mean()),
                           "test": float(cens_test.mean()) if len(cens_test) else None},
        "val_dist_metrics": val_pm or None,
        "test_dist_metrics": test_pm or None,
        "val_metrics": val_met,
        "test_metrics": test_met,
        "metric_aggregation": "within-model metrics, count-weighted mean over models",
        "versions": {"python": sys.version.split()[0], "torch": torch.__version__, "transformers": transformers.__version__,
                     **{pkg: version(pkg) for pkg in ("numpy", "pandas", "pyarrow", "scipy", "scikit-learn")}},
    }
    with open(run_dir / "meta.json", "w") as f:
        json.dump(meta, f, indent=2, default=str)
    print(f"[train] wrote {run_dir}")
    return {"run_dir": str(run_dir), "meta": meta}


if __name__ == "__main__":
    main()
