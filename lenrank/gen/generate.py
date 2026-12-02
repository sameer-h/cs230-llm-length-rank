"""Answer LMSYS-Chat-1M prompts with Qwen2.5-1.5B-Instruct, in resumable chunks.

    python -m lenrank.gen.generate --data_dir data/processed --out_dir data/qwen_gen --stage test
"""
from __future__ import annotations

import os

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import argparse
import copy
import functools
import gc
import hashlib
import importlib.util
import json
import math
import platform
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from lenrank.gen import (
    BUDGET_MAIN,
    BUDGET_VAL,
    CHUNK_META_KEY,
    DEFAULT_MODEL,
    STAGE_CONFIG,
    STAGE_ORDER,
    STAGES,
    Stage,
    chunk_paths,
    read_chunk_meta,
    stage_target,
    unique_prompts,
)

TOKENIZE_BLOCK = 4096
SEED_MOD = 2**31 - 1024
VLLM_DTYPE = {"float16": "half", "bfloat16": "bfloat16", "float32": "float32", "auto": "auto"}
CENSOR_WARN_SHARE = 0.5


def log(msg: str) -> None:
    print(f"[gen] {msg}", flush=True)


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _fmt_dur(seconds: float) -> str:
    if not np.isfinite(seconds):
        return "?"
    s = int(round(seconds))
    h, rem = divmod(s, 3600)
    m, s = divmod(rem, 60)
    return f"{h}h{m:02d}m" if h else (f"{m}m{s:02d}s" if m else f"{s}s")


def model_id(name: str) -> str:
    """Model name used when checking settings."""
    return Path(str(name).rstrip("/")).name.lower()


def _hash_int(text: str) -> int:
    return int.from_bytes(hashlib.sha1(text.encode("utf-8")).digest()[:8], "big")


def request_seeds(seed: int, stage: str, prompt_hashes) -> np.ndarray:
    """One sampling seed per request."""
    return np.array([_hash_int(f"{seed}|{stage}|{h}") % SEED_MOD for h in prompt_hashes], dtype=np.int64)


def batch_seed(seed: int, stage: str, chunk: int, batch: int) -> int:
    return _hash_int(f"{seed}|{stage}|chunk{chunk}|batch{batch}") % SEED_MOD


def chat_texts(tokenizer, prompts: list[str]) -> list[str]:
    """Render each prompt as one user turn with the tokenizer's chat template."""
    return [
        tokenizer.apply_chat_template([{"role": "user", "content": p}], tokenize=False, add_generation_prompt=True)
        for p in prompts
    ]


def encode_prompts(tokenizer, prompts: list[str]) -> tuple[list[list[int]], np.ndarray, np.ndarray]:
    """Chat-formatted input ids, their lengths, and the raw prompt lengths (Qwen tokens)."""
    if not prompts:
        return [], np.zeros(0, np.int64), np.zeros(0, np.int64)
    ids = tokenizer(chat_texts(tokenizer, prompts), add_special_tokens=False)["input_ids"]
    raw = tokenizer(list(prompts), add_special_tokens=False)["input_ids"]
    input_len = np.fromiter(map(len, ids), dtype=np.int64, count=len(ids))
    prompt_len = np.fromiter(map(len, raw), dtype=np.int64, count=len(raw))
    return ids, input_len, prompt_len


def _write_parquet_atomic(df: pd.DataFrame, path: Path, meta: dict | None = None) -> None:
    table = pa.Table.from_pandas(df, preserve_index=False)
    if meta is not None:
        table = table.replace_schema_metadata({**(table.schema.metadata or {}), CHUNK_META_KEY: json.dumps(meta).encode()})
    tmp = path.with_name(path.name + ".tmp")
    pq.write_table(table, tmp)
    os.replace(tmp, path)


def _write_json_atomic(obj: dict, path: Path) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2))
    os.replace(tmp, path)


def prompt_manifest(out_dir: Path, pool: pd.DataFrame, split: str, need: int, tokenizer, args) -> pd.DataFrame:
    """The fixed list of prompts for a split, in order."""
    path = out_dir / f"prompts_{split}.parquet"
    meta_path = out_dir / f"prompts_{split}.json"
    key = {"split": split, "seed": args.seed, "model_id": model_id(args.model),
           "max_prompt_tokens": args.max_prompt_tokens, "n_unique": int(len(pool))}
    cols = ["rank", "prompt_hash", "prompt_len_qwen", "input_len"]
    if path.exists() and meta_path.exists():
        meta = json.loads(meta_path.read_text())
        diffs = {k: (meta.get(k), v) for k, v in key.items() if meta.get(k) != v}
        if diffs:
            raise SystemExit(f"[gen] {path} was built with different settings {diffs} (saved, current); "
                             "use a new --out_dir or restore the original settings.")
        man = pd.read_parquet(path)
        n_scanned = int(meta["n_scanned"])
    else:
        man = pd.DataFrame({c: pd.Series(dtype="int32" if c != "prompt_hash" else "object") for c in cols})
        n_scanned = 0
    parts, n_have, grew = [man], len(man), False
    while n_have < need and n_scanned < len(pool):
        block = pool.iloc[n_scanned:n_scanned + TOKENIZE_BLOCK]
        _, input_len, prompt_len = encode_prompts(tokenizer, block["prompt"].tolist())
        keep = input_len <= args.max_prompt_tokens
        parts.append(pd.DataFrame({
            "prompt_hash": block["prompt_hash"].to_numpy()[keep],
            "prompt_len_qwen": prompt_len[keep].astype(np.int32),
            "input_len": input_len[keep].astype(np.int32),
        }))
        n_have += int(keep.sum())
        n_scanned += len(block)
        grew = True
    if grew:
        man = pd.concat(parts, ignore_index=True)
        man["rank"] = np.arange(len(man), dtype=np.int32)
        man = man[cols]
        _write_parquet_atomic(man, path)
        _write_json_atomic({**key, "n_scanned": n_scanned, "n_kept": int(len(man)),
                            "n_dropped_too_long": int(n_scanned - len(man)), "updated_utc": _utc_now()}, meta_path)
        log(f"{split}: scanned {n_scanned:,} unique prompts, kept {len(man):,}, skipped "
            f"{n_scanned - len(man):,} longer than {args.max_prompt_tokens} tokens")
    if len(man) < need:
        raise SystemExit(f"[gen] split {split} has only {len(man):,} prompts within {args.max_prompt_tokens} "
                         f"tokens; {need:,} needed")
    return man


@dataclass
class GenOutput:
    """Generated responses and their lengths."""

    resp_len: np.ndarray
    finish_reason: np.ndarray
    text: np.ndarray


def trim_generated(gen: np.ndarray, stop_ids) -> tuple[np.ndarray, np.ndarray]:
    """Lengths of generated rows up to and including their first stop token."""
    is_stop = np.isin(gen, np.asarray(list(stop_ids)))
    stopped = is_stop.any(axis=1)
    length = np.where(stopped, is_stop.argmax(axis=1) + 1, gen.shape[1])
    return length.astype(np.int64), stopped


def _transformers_dtype_kwarg() -> str:
    """Name of the dtype argument for this transformers version."""
    import transformers
    from packaging.version import Version

    return "dtype" if Version(transformers.__version__) >= Version("4.56") else "torch_dtype"


def _resolve_device(name: str):
    import torch

    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    mps = getattr(torch.backends, "mps", None)
    if mps is not None and mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


class HFBackend:
    """Batched sampling with transformers generate."""

    name = "hf"

    def __init__(self, args, tokenizer) -> None:
        import torch
        from transformers import AutoModelForCausalLM

        self.device = _resolve_device(args.device)
        if args.device == "auto" and self.device.type == "cpu":
            raise SystemExit("[gen] no GPU is visible to PyTorch, so generation would run on the CPU. Check "
                             "`nvidia-smi` and that torch.cuda.is_available() is True (a torch build for a newer "
                             "CUDA driver than the machine has is a common cause), or pass --device cpu.")
        want = {"float16": torch.float16, "bfloat16": torch.bfloat16, "float32": torch.float32, "auto": None}[args.dtype]
        if self.device.type != "cuda":
            if want not in (None, torch.float32):
                log(f"hf backend on {self.device.type}: using float32 instead of {args.dtype}")
            want = torch.float32
        elif want is None:
            want = torch.float16
        self.dtype = want
        model = AutoModelForCausalLM.from_pretrained(args.model, **{_transformers_dtype_kwarg(): want})
        self.model = model.to(self.device).eval()
        self.tokenizer = tokenizer
        self.batch_size = int(args.hf_batch_size)
        cfg = copy.deepcopy(self.model.generation_config)
        stop = cfg.eos_token_id
        stop = set([] if stop is None else ([stop] if isinstance(stop, int) else list(stop)))
        if tokenizer.eos_token_id is not None:
            stop.add(int(tokenizer.eos_token_id))
        if not stop:
            raise SystemExit("[gen] the model defines no end-of-sequence token")
        self.stop_ids = sorted(stop)
        self.pad_id = int(tokenizer.pad_token_id) if tokenizer.pad_token_id is not None else self.stop_ids[0]
        cfg.do_sample = True
        cfg.max_new_tokens = int(args.max_tokens)
        cfg.num_return_sequences = 1
        cfg.eos_token_id = self.stop_ids
        cfg.pad_token_id = self.pad_id
        self.gen_config = cfg
        self.device_name = (torch.cuda.get_device_name(self.device) if self.device.type == "cuda" else self.device.type)

    def sampling_summary(self) -> dict:
        c = self.gen_config
        return {k: getattr(c, k, None) for k in ("temperature", "top_p", "top_k", "repetition_penalty", "max_new_tokens")}

    def generate(self, input_ids: list[list[int]], n: int, seeds, batch_seeds: Callable[[int], int]) -> GenOutput:
        """Sample n responses per prompt."""
        import torch

        n_prompts = len(input_ids)
        lens = np.fromiter(map(len, input_ids), dtype=np.int64, count=n_prompts)
        p_of = np.repeat(np.arange(n_prompts), n)
        order = np.argsort(-lens[p_of], kind="stable")
        resp_len = np.zeros(p_of.size, np.int64)
        stopped = np.zeros(p_of.size, bool)
        text = np.empty(p_of.size, dtype=object)
        for b, start in enumerate(range(0, p_of.size, self.batch_size)):
            sel = order[start:start + self.batch_size]
            width = int(lens[p_of[sel]].max())
            ids = np.full((sel.size, width), self.pad_id, dtype=np.int64)
            mask = np.zeros((sel.size, width), dtype=np.int64)
            for r, item in enumerate(sel):
                seq = input_ids[p_of[item]]
                ids[r, width - len(seq):] = seq
                mask[r, width - len(seq):] = 1
            torch.manual_seed(batch_seeds(b))
            with torch.inference_mode():
                out = self.model.generate(
                    input_ids=torch.from_numpy(ids).to(self.device),
                    attention_mask=torch.from_numpy(mask).to(self.device),
                    generation_config=self.gen_config,
                )
            new = out[:, width:].cpu().numpy()
            length, stop = trim_generated(new, self.stop_ids)
            resp_len[sel], stopped[sel] = length, stop
            decoded = self.tokenizer.batch_decode([new[r, :length[r]].tolist() for r in range(sel.size)], skip_special_tokens=True)
            for item, t in zip(sel, decoded, strict=True):
                text[item] = t
        finish = np.where(stopped, "stop", "length").astype(object)
        return GenOutput(resp_len.reshape(n_prompts, n), finish.reshape(n_prompts, n), text.reshape(n_prompts, n))


class VLLMBackend:
    """Offline inference with vLLM."""

    name = "vllm"

    def __init__(self, args) -> None:
        from vllm import LLM

        kwargs = dict(
            model=args.model,
            dtype=VLLM_DTYPE[args.dtype],
            max_model_len=int(args.max_model_len),
            gpu_memory_utilization=float(args.gpu_mem),
            seed=int(args.seed),
            enforce_eager=bool(args.enforce_eager),
        )
        if args.max_num_seqs:
            kwargs["max_num_seqs"] = int(args.max_num_seqs)
        if args.attention_backend:
            kwargs["attention_backend"] = args.attention_backend
        self.llm = LLM(**kwargs)
        self.base = self.llm.get_default_sampling_params()
        self.base.max_tokens = int(args.max_tokens)
        self.max_tokens = int(args.max_tokens)
        try:
            import torch

            self.device_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cuda"
        except Exception:
            self.device_name = "cuda"

    def sampling_summary(self) -> dict:
        b = self.base
        return {k: getattr(b, k, None) for k in ("temperature", "top_p", "top_k", "repetition_penalty", "max_tokens")}

    def _params(self, n: int, seed: int | None):
        sp = self.base.clone() if hasattr(self.base, "clone") else copy.deepcopy(self.base)
        sp.n = int(n)
        sp.max_tokens = self.max_tokens
        sp.seed = None if seed is None else int(seed)
        return sp

    def generate(self, input_ids: list[list[int]], n: int, seeds, batch_seeds: Callable[[int], int]) -> GenOutput:
        """Sample n responses per prompt."""
        prompts = [{"prompt_token_ids": list(map(int, ids))} for ids in input_ids]
        if seeds is None:
            params = self._params(n, None)
        else:
            params = [self._params(n, s) for s in seeds]
        outs = self.llm.generate(prompts, params, use_tqdm=True)
        n_prompts = len(input_ids)
        resp_len = np.zeros((n_prompts, n), np.int64)
        finish = np.empty((n_prompts, n), dtype=object)
        text = np.empty((n_prompts, n), dtype=object)
        for p, out in enumerate(outs):
            comps = sorted(out.outputs, key=lambda c: c.index)
            if len(comps) != n:
                raise RuntimeError(f"vLLM returned {len(comps)} samples for a request with n={n}")
            for k, c in enumerate(comps):
                resp_len[p, k] = len(c.token_ids)
                finish[p, k] = c.finish_reason if c.finish_reason is not None else "unknown"
                text[p, k] = c.text
        return GenOutput(resp_len, finish, text)


def _vllm_installed() -> bool:
    return importlib.util.find_spec("vllm") is not None


def _cuda_available() -> bool:
    """Whether an NVIDIA GPU is visible (asks nvidia-smi)."""
    exe = shutil.which("nvidia-smi")
    if exe is None:
        return False
    try:
        res = subprocess.run([exe, "-L"], capture_output=True, text=True, timeout=60)
    except Exception:
        return False
    return res.returncode == 0 and "GPU" in res.stdout


def _release_cuda_memory() -> None:
    gc.collect()
    try:
        import torch

        if torch.cuda.is_initialized():
            torch.cuda.empty_cache()
    except Exception:
        pass


def init_backend(args, tokenizer):
    """Load the generation backend."""
    reason = None
    if args.backend in ("auto", "vllm"):
        if args.backend == "auto" and not _vllm_installed():
            reason = "vLLM is not installed"
        elif args.backend == "auto" and not _cuda_available():
            reason = "no CUDA GPU is visible"
        else:
            try:
                return VLLMBackend(args), None
            except Exception as exc:
                if args.backend == "vllm":
                    raise
                reason = f"vLLM failed to start ({type(exc).__name__}: {str(exc).strip()[:500]})"
                _release_cuda_memory()
        log(f"backend auto: using Hugging Face transformers generate because {reason}. "
            "This is far slower than vLLM; see the throughput log before committing to a long run.")
    return HFBackend(args, tokenizer), reason


def _versions() -> dict:
    out = {"python": platform.python_version()}
    for mod in ("torch", "transformers", "vllm"):
        try:
            out[mod] = __import__(mod).__version__
        except Exception:
            out[mod] = None
    return out


def stage_settings(stage: Stage, args) -> dict:
    """Settings that define a stage's output."""
    chunk_prompts = int(args.chunk_prompts) if args.chunk_prompts else max(1, math.ceil(args.chunk_gens / stage.n_samples))
    return {
        "model_id": model_id(args.model),
        "seed": int(args.seed),
        "max_tokens": int(args.max_tokens),
        "max_prompt_tokens": int(args.max_prompt_tokens),
        "size_scale": float(args.size_scale),
        "seed_per_request": bool(args.seed_per_request),
        "chunk_prompts": chunk_prompts,
    }


def _settings_hash(settings: dict) -> str:
    return hashlib.sha1(json.dumps(settings, sort_keys=True).encode()).hexdigest()[:12]


def chunk_ranges(n_prompts: int, chunk_prompts: int) -> list[tuple[int, int]]:
    return [(r0, min(r0 + chunk_prompts, n_prompts)) for r0 in range(0, n_prompts, chunk_prompts)]


def chunk_path(out_dir: Path, stage: str, k: int) -> Path:
    return out_dir / stage / f"chunk_{k:05d}.parquet"


def chunk_complete(path: Path, r0: int, r1: int, stage: Stage, settings_hash: str) -> bool:
    """Whether a chunk file is finished."""
    if not path.exists():
        return False
    try:
        meta = read_chunk_meta(path)
    except Exception:
        return False
    if meta.get("settings_hash") not in (None, settings_hash):
        raise SystemExit(f"[gen] {path} was generated with different settings; use a new --out_dir")
    start, end = meta.get("rank_start"), meta.get("rank_end", -1)
    return (
        start == r0 and end >= r1
        and meta.get("sample_start") == stage.sample_start and meta.get("sample_end") == stage.sample_end
        and meta.get("n_rows") == (end - start) * stage.n_samples
    )


def rows_on_disk(out_dir: Path, stage: str) -> int:
    total = 0
    for p in chunk_paths(out_dir, stage):
        try:
            total += int(read_chunk_meta(p).get("n_rows", 0))
        except Exception:
            pass
    return total


def check_stage_config(out_dir: Path, stage: Stage, settings: dict, args) -> dict:
    """Write the stage settings file, or stop if the settings changed."""
    sdir = out_dir / stage.name
    sdir.mkdir(parents=True, exist_ok=True)
    path = sdir / STAGE_CONFIG
    saved = None
    if path.exists():
        try:
            saved = json.loads(path.read_text())
        except ValueError:
            saved = None
    if saved is not None:
        old = saved.get("settings", {})
        diffs = {k: (old.get(k), v) for k, v in settings.items() if old.get(k) != v}
        if diffs:
            raise SystemExit(f"[gen] {sdir} holds output made with different settings {diffs} (saved, current); "
                             "use a new --out_dir or delete that stage directory.")
    target = stage_target(stage, args.size_scale)
    cfg = {
        "stage": stage.name, "split": stage.split,
        "sample_start": stage.sample_start, "sample_end": stage.sample_end,
        "design_n_prompts": stage.n_prompts, "n_prompts": target,
        "n_chunks": len(chunk_ranges(target, settings["chunk_prompts"])),
        "settings": settings, "settings_hash": _settings_hash(settings),
        "model": args.model, "max_model_len": args.max_model_len, "updated_utc": _utc_now(),
    }
    same = lambda c: {k: v for k, v in c.items() if k != "updated_utc"}
    if saved is not None and same(saved) == same(cfg):
        return saved
    _write_json_atomic(cfg, path)
    return cfg


def write_stage_configs(args) -> list[dict]:
    """Write the stage settings files without generating anything."""
    out_dir = Path(args.out_dir).expanduser()
    return [check_stage_config(out_dir, STAGES[name], stage_settings(STAGES[name], args), args)
            for name in expand_stages(args.stage)]


def _append_csv(row: dict, path: Path) -> None:
    pd.DataFrame([row]).to_csv(path, mode="a", header=not path.exists(), index=False)


def _append_jsonl(obj: dict, path: Path) -> None:
    with open(path, "a") as fh:
        fh.write(json.dumps(obj, default=str) + "\n")


def chunk_frame(stage: Stage, r0: int, r1: int, hashes: np.ndarray, prompt_len: np.ndarray, input_len: np.ndarray,
                out: GenOutput, max_tokens: int, save_text: bool) -> pd.DataFrame:
    """Rows of one chunk in the output schema."""
    n = stage.n_samples
    resp_len = out.resp_len.reshape(-1)
    finish = pd.Series(out.finish_reason.reshape(-1)).fillna("unknown").astype(str).to_numpy()
    df = pd.DataFrame({
        "prompt_hash": np.repeat(np.asarray(hashes, dtype=object), n),
        "split": stage.split,
        "stage": stage.name,
        "rank": np.repeat(np.arange(r0, r1, dtype=np.int32), n),
        "sample_idx": np.tile(np.arange(stage.sample_start, stage.sample_end, dtype=np.int32), r1 - r0),
        "prompt_len_qwen": np.repeat(prompt_len.astype(np.int32), n),
        "input_len": np.repeat(input_len.astype(np.int32), n),
        "resp_len": resp_len.astype(np.int32),
        "finish_reason": finish,
        "censored": (finish == "length") | (resp_len >= max_tokens),
    })
    if save_text:
        df["response"] = out.text.reshape(-1)
    return df


def expand_stages(names: list[str]) -> list[str]:
    if "all" in names:
        return list(STAGE_ORDER)
    return [s for s in STAGE_ORDER if s in names]


def run(args, on_chunk_complete: Callable[[Path], None] | None = None) -> dict:
    """Run the requested stages."""
    out_dir = Path(args.out_dir).expanduser()
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.max_prompt_tokens + args.max_tokens > args.max_model_len:
        raise SystemExit(f"[gen] --max_prompt_tokens ({args.max_prompt_tokens}) + --max_tokens ({args.max_tokens}) "
                         f"must not exceed --max_model_len ({args.max_model_len})")
    stages = expand_stages(args.stage)

    plan = []
    for name in stages:
        st = STAGES[name]
        settings = stage_settings(st, args)
        cfg = check_stage_config(out_dir, st, settings, args)
        n_run = cfg["n_prompts"] if not args.limit_prompts else min(cfg["n_prompts"], int(args.limit_prompts))
        ranges = chunk_ranges(n_run, settings["chunk_prompts"])
        todo = [k for k, (r0, r1) in enumerate(ranges)
                if not chunk_complete(chunk_path(out_dir, name, k), r0, r1, st, cfg["settings_hash"])]
        if getattr(args, "shard", None):
            try:
                shard, n_shards = (int(v) for v in str(args.shard).split("/"))
            except ValueError:
                shard, n_shards = -1, 0
            if not 0 <= shard < n_shards:
                raise SystemExit(f"[gen] --shard must be i/n with 0 <= i < n, got {args.shard}")
            todo = [k for k in todo if k % n_shards == shard]
        plan.append({"stage": st, "settings": settings, "hash": cfg["settings_hash"], "n_run": n_run,
                     "ranges": ranges, "todo": todo})
        log(f"{name}: {n_run:,} prompts x {st.n_samples} sample{'s' * (st.n_samples > 1)} in {len(ranges)} chunk{'s' * (len(ranges) != 1)} of "
            f"{settings['chunk_prompts']} prompts; {len(ranges) - len(todo)} done, {len(todo)} to do")
    summary = {"out_dir": str(out_dir), "stages": {p["stage"].name: {"chunks_written": 0, "rows_written": 0} for p in plan},
               "backend": None, "fallback_reason": None}
    if not any(p["todo"] for p in plan):
        log("nothing to do: every requested chunk exists")
        summary["nothing_to_do"] = True
        return summary
    summary["nothing_to_do"] = False

    done_rows = {s: rows_on_disk(out_dir, s) for s in STAGE_ORDER}
    target_rows = {s: stage_target(STAGES[s], args.size_scale) * STAGES[s].n_samples for s in STAGE_ORDER}

    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    pools, manifests = {}, {}
    for split in dict.fromkeys(p["stage"].split for p in plan if p["todo"]):
        need = max(p["n_run"] for p in plan if p["todo"] and p["stage"].split == split)
        pools[split] = unique_prompts(args.data_dir, split, args.seed)
        manifests[split] = prompt_manifest(out_dir, pools[split], split, need, tokenizer, args)
        pools[split] = pools[split].set_index("prompt_hash")["prompt"]

    t0 = time.perf_counter()
    backend, reason = init_backend(args, tokenizer)
    init_s = time.perf_counter() - t0
    session = f"{_utc_now()}-{os.getpid()}"
    summary.update(backend=backend.name, fallback_reason=reason)
    log(f"backend {backend.name} on {backend.device_name}, ready in {init_s:.1f} s; sampling {backend.sampling_summary()}")
    _append_jsonl({
        "session": session, "time_utc": _utc_now(), "backend": backend.name, "requested_backend": args.backend,
        "fallback_reason": reason, "device": backend.device_name, "init_seconds": round(init_s, 2),
        "sampling": backend.sampling_summary(), "versions": _versions(), "argv": sys.argv[1:], "args": vars(args),
    }, out_dir / "sessions.jsonl")

    run_gens, run_secs, shown_sample = 0, 0.0, False
    for p in plan:
        st, todo = p["stage"], p["todo"]
        if not todo:
            continue
        man = manifests[st.split]
        stage_gens, stage_secs = 0, 0.0
        for i, k in enumerate(todo):
            t_chunk = time.perf_counter()
            r0, r1 = p["ranges"][k]
            rows = man.iloc[r0:r1]
            hashes = rows["prompt_hash"].to_numpy()
            ids, input_len, prompt_len = encode_prompts(tokenizer, pools[st.split].loc[hashes].tolist())
            if not np.array_equal(input_len, rows["input_len"].to_numpy()):
                log(f"warning: {st.name} chunk {k}: token counts differ from prompts_{st.split}.parquet "
                    "(tokenizer changed since the list was built?)")
            seeds = request_seeds(args.seed, st.name, hashes) if args.seed_per_request else None
            t_gen = time.perf_counter()
            out = backend.generate(ids, st.n_samples, seeds, functools.partial(batch_seed, args.seed, st.name, k))
            secs = time.perf_counter() - t_gen

            df = chunk_frame(st, r0, r1, hashes, prompt_len, input_len, out, args.max_tokens, args.save_text)
            meta = {"stage": st.name, "split": st.split, "chunk": k, "rank_start": r0, "rank_end": r1,
                    "sample_start": st.sample_start, "sample_end": st.sample_end, "n_rows": int(len(df)),
                    "settings_hash": p["hash"], "backend": backend.name, "created_utc": _utc_now()}
            path = chunk_path(out_dir, st.name, k)
            prev_rows = int(read_chunk_meta(path).get("n_rows", 0)) if path.exists() else 0
            _write_parquet_atomic(df, path, meta)
            chunk_secs = time.perf_counter() - t_chunk

            n_gen, out_tok = int(len(df)), int(df["resp_len"].sum())
            cens = float(df["censored"].mean())
            _append_csv({
                "time_utc": _utc_now(), "session": session, "stage": st.name, "chunk": k, "backend": backend.name,
                "device": backend.device_name, "n_prompts": int(r1 - r0), "n_gen": n_gen,
                "input_tokens": int(input_len.sum()), "output_tokens": out_tok, "seconds": round(secs, 3),
                "chunk_seconds": round(chunk_secs, 3), "tokens_per_s": round(out_tok / max(secs, 1e-9), 2),
                "gens_per_s": round(n_gen / max(secs, 1e-9), 4), "mean_resp_len": round(out_tok / max(n_gen, 1), 2),
                "censored_share": round(cens, 4),
            }, out_dir / "throughput.csv")

            done_rows[st.name] += n_gen - prev_rows
            stage_gens += n_gen
            stage_secs += secs
            run_gens += n_gen
            run_secs += secs
            summary["stages"][st.name]["chunks_written"] += 1
            summary["stages"][st.name]["rows_written"] += n_gen
            left_stage = sum((b - a) * st.n_samples for a, b in (p["ranges"][j] for j in todo[i + 1:]))
            left_main = sum(max(target_rows[s] - done_rows[s], 0) for s in STAGE_ORDER if s != "val")
            left_val = max(target_rows["val"] - done_rows["val"], 0)
            rate_stage, rate_run = stage_gens / max(stage_secs, 1e-9), run_gens / max(run_secs, 1e-9)
            log(f"{st.name} chunk {k + 1}/{len(p['ranges'])}: {n_gen:,} gens, {out_tok:,} tokens in {secs:.1f} s "
                f"({out_tok / max(secs, 1e-9):,.0f} tok/s, {n_gen / max(secs, 1e-9):.2f} gen/s), censored {cens:.1%} | "
                f"stage left {_fmt_dur(left_stage / rate_stage)} | budget left {left_main:,} gens "
                f"(+{left_val:,} val) ~ {_fmt_dur((left_main + left_val) / rate_run)} at this run's rate")
            if cens > CENSOR_WARN_SHARE:
                log(f"warning: {cens:.0%} of this chunk hit the {args.max_tokens}-token cap; inspect the responses "
                    "for degenerate output (e.g. repeated characters from float16 overflow)")
            if not shown_sample:
                shown_sample = True
                t = str(out.text[0, 0])
                log(f"sample response (rank {r0}, sample {st.sample_start}, {int(out.resp_len[0, 0])} tokens, "
                    f"{out.finish_reason[0, 0]}): {t[:300]!r}{' ...' if len(t) > 300 else ''}")
            if on_chunk_complete is not None:
                on_chunk_complete(path)
    if run_secs > 0:
        log(f"done: {run_gens:,} generations in {_fmt_dur(run_secs)} of generation time "
            f"({run_gens / run_secs:.2f} gen/s); throughput log {out_dir / 'throughput.csv'}")
    summary.update(run_generations=run_gens, run_seconds=run_secs, init_seconds=init_s,
                   budget_main=BUDGET_MAIN, budget_val=BUDGET_VAL)
    return summary


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Generate Qwen2.5-1.5B-Instruct responses (nested budget design).")
    p.add_argument("--data_dir", default="data/processed", help="processed LMSYS splits (train/val/test.parquet)")
    p.add_argument("--out_dir", default="data/qwen_gen")
    p.add_argument("--stage", nargs="+", default=["test"], choices=[*STAGE_ORDER, "all"],
                   help="one or more stages, or all (= test train_l1 train_l4 train_l20 val, in that order)")
    p.add_argument("--model", default=DEFAULT_MODEL, help="Hub id or local directory")
    p.add_argument("--backend", default="auto", choices=["auto", "vllm", "hf"])
    p.add_argument("--dtype", default="float16", choices=list(VLLM_DTYPE),
                   help="float16 on a T4 (no bfloat16); the hf backend uses float32 off CUDA")
    p.add_argument("--max_tokens", type=int, default=2048, help="cap on new tokens; capped responses are censored")
    p.add_argument("--max_model_len", type=int, default=4096, help="vLLM context length")
    p.add_argument("--max_prompt_tokens", type=int, default=2048, help="skip prompts whose chat input is longer")
    p.add_argument("--gpu_mem", type=float, default=0.85, help="vLLM gpu_memory_utilization")
    p.add_argument("--max_num_seqs", type=int, default=None, help="vLLM concurrent sequences (default: vLLM's)")
    p.add_argument("--attention_backend", default=None, help="optional vLLM attention backend")
    p.add_argument("--enforce_eager", action="store_true", help="vLLM without CUDA graphs (faster start, slower decode)")
    p.add_argument("--chunk_gens", type=int, default=4000,
                   help="generations per output chunk; chunk_prompts = ceil(chunk_gens / samples per prompt)")
    p.add_argument("--chunk_prompts", type=int, default=None, help="prompts per chunk (overrides --chunk_gens)")
    p.add_argument("--limit_prompts", type=int, default=None, help="cap every stage at this many prompts (smoke tests)")
    p.add_argument("--shard", default=None,
                   help="i/n: write only chunks whose index k has k %% n == i, so n workers can share one --out_dir "
                        "(build the prompt list once before starting them)")
    p.add_argument("--size_scale", type=float, default=1.0,
                   help="scale all stage sizes (rounded up), keeping the nesting; for rehearsals and tests")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--no_seed_per_request", dest="seed_per_request", action="store_false",
                   help="vLLM: seed only the engine instead of every request")
    p.add_argument("--save_text", dest="save_text", action="store_true", default=True, help="store responses (default)")
    p.add_argument("--no_save_text", dest="save_text", action="store_false")
    p.add_argument("--hf_batch_size", type=int, default=32, help="sequences per transformers generate call")
    p.add_argument("--device", default="auto", help="hf backend: auto | cuda | mps | cpu")
    return p


def main(argv: list[str] | None = None) -> dict:
    return run(build_parser().parse_args(argv))


if __name__ == "__main__":
    main()
