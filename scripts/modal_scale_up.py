"""Two follow-up jobs on Modal: a larger equal-budget dataset, and the recompute-cost measurement.

Launch from the repository root (detached):

    python -m scripts.modal_scale_up --request experiments/scale_launch.json

The request lists "actions" and their settings:

    generate      Generate the training stages at --size_scale (4 gives 160,000 x 1, 40,000 x 4 and
                  8,000 x 20) into /data/<gen_name> with the settings of the original run, on
                  "shards" T4 workers in parallel, then build the arms in /data/<arms_name> with the
                  original validation and test sets (/data/qwen_gen). Progress is written to
                  /data/<gen_name>/scale_status.json. Rerunning resumes: finished chunks are kept.
    measure_cost  Time prefill and decode of the served model in vLLM on a T4 and write
                  /data/cost_measurement/result.json. The simulator's recompute cost c is the time
                  to prefill one token divided by the time of one decode step.

Train on the new arms with scripts/modal_arms_study.py and "arms_name": "<arms_name>".
"""
from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import modal

app = modal.App("lenrank-scale-up")
volume = modal.Volume.from_name("lenrank-qwen-data", create_if_missing=False, version=2)
# Same packages as scripts/modal_generate.py so Modal reuses that image.
gen_image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "numpy>=1.24",
        "pandas>=2.0",
        "pyarrow>=14",
        "transformers>=4.40",
        "tokenizers>=0.15",
        "vllm==0.19.0",
    )
    .add_local_python_source("lenrank")
)
ROOT = Path("/data")
ORIGINAL_GEN = "qwen_gen"  # validation and test stages, and the settings to reproduce
MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
TRAIN = ("train_l1", "train_l4", "train_l20")


def _name(value: str) -> str:
    if not value or Path(value).name != value or value in (".", ".."):
        raise ValueError("directory names must be a single path component")
    return value


def _now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, sort_keys=True) + "\n")


def gen_argv(out_dir: str | Path, size_scale: float, shard: str | None = None) -> list[str]:
    """Arguments of lenrank.gen.generate: the original run's settings (scripts/modal_generate.py) at another scale."""
    argv = ["--data_dir", str(ROOT / "processed"), "--out_dir", str(out_dir), "--stage", *TRAIN, "--model", MODEL,
            "--backend", "vllm", "--attention_backend", "TRITON_ATTN", "--max_tokens", "2048",
            "--max_model_len", "4096", "--max_prompt_tokens", "2048", "--gpu_mem", "0.85", "--chunk_gens", "4000",
            "--seed", "0", "--size_scale", str(float(size_scale))]
    return argv + (["--shard", shard] if shard else [])


def load_request(path: str | Path) -> dict:
    request = {"gen_name": "qwen_gen_x4", "arms_name": "qwen_arms_v2", "size_scale": 4.0, "shards": 10,
               **json.loads(Path(path).read_text())}
    if not request.get("actions") or set(request["actions"]) - {"generate", "measure_cost"}:
        raise ValueError("actions must be a non-empty subset of generate and measure_cost")
    _name(request["gen_name"]), _name(request["arms_name"])
    if request["gen_name"] == ORIGINAL_GEN or request["size_scale"] <= 0 or int(request["shards"]) < 1:
        raise ValueError("gen_name must differ from the original run, with a positive size_scale and shards")
    return request


@app.function(image=gen_image, gpu="T4", timeout=24 * 60 * 60, volumes={"/data": volume}, max_containers=10,
              retries=2)
def gen_worker(shard: int, n_shards: int, gen_name: str, size_scale: float) -> dict:
    from lenrank.gen import generate

    volume.reload()
    args = generate.build_parser().parse_args(gen_argv(ROOT / _name(gen_name), size_scale, f"{shard}/{n_shards}"))
    summary = generate.run(args, on_chunk_complete=lambda _path: volume.commit())
    volume.commit()
    return {"shard": shard, "stages": summary["stages"]}


@app.function(image=gen_image, cpu=4, memory=32768, timeout=60 * 60, volumes={"/data": volume})
def prepare_scaled(gen_name: str, arms_name: str, size_scale: float) -> dict:
    import os
    import tempfile
    import uuid

    from lenrank.gen.prepare_experiment import prepare

    volume.reload()
    final = ROOT / _name(arms_name)
    if final.exists():
        raise FileExistsError(f"{final} already exists")
    # One directory that looks like a generation run: the new training stages, the original evaluation stages.
    view = Path(tempfile.mkdtemp(prefix="gen-view-"))
    for source, names in ((ROOT / _name(gen_name), (*TRAIN, "prompts_train.parquet", "prompts_train.json")),
                          (ROOT / ORIGINAL_GEN, ("val", "test", "prompts_val.parquet", "prompts_val.json",
                                                 "prompts_test.parquet", "prompts_test.json"))):
        for name in names:
            if (source / name).exists():
                os.symlink(source / name, view / name)
    staging = ROOT / f".{arms_name}-{uuid.uuid4().hex}"
    report = prepare(view, ROOT / "processed", staging, train_scale=float(size_scale))
    staging.rename(final)
    volume.commit()
    return {"output": str(final), "arms": report["arms"]}


@app.function(image=gen_image, cpu=4, memory=16384, timeout=24 * 60 * 60, volumes={"/data": volume})
def generate_scaled(gen_name: str, arms_name: str, size_scale: float, n_shards: int) -> dict:
    from transformers import AutoTokenizer

    from lenrank.gen import STAGES, generate, stage_target, unique_prompts

    volume.reload()
    out = ROOT / _name(gen_name)
    status = {"state": "listing prompts", "gen_name": gen_name, "arms_name": arms_name, "size_scale": size_scale,
              "shards": n_shards, "started_utc": _now(), "rounds": []}

    def save(**changes) -> None:
        status.update(changes, updated_utc=_now())
        _write_json(out / "scale_status.json", status)
        volume.commit()

    save()
    try:
        # The frozen prompt list is shared by every worker, so it is built once, before they start.
        args = generate.build_parser().parse_args(gen_argv(out, size_scale))
        need = stage_target(STAGES["train_l1"], size_scale)
        manifest = generate.prompt_manifest(out, unique_prompts(args.data_dir, "train", args.seed), "train", need,
                                            AutoTokenizer.from_pretrained(args.model), args)
        generate.write_stage_configs(args)  # once, here: workers that all wrote these files tripped over each other
        save(state="generating", prompts=int(len(manifest)))
        for _ in range(3):  # a worker that was interrupted leaves chunks for the next round
            results = list(gen_worker.map(range(n_shards), kwargs={"n_shards": n_shards, "gen_name": gen_name,
                                                                   "size_scale": size_scale}, return_exceptions=True))
            failed = [f"{type(r).__name__}: {r}"[:300] for r in results if isinstance(r, BaseException)]
            status["rounds"].append({"finished_utc": _now(), "failures": failed})
            save()
            if not failed:
                break
        else:
            raise RuntimeError("generation workers kept failing")
        save(state="building arms")
        arms = prepare_scaled.remote(gen_name, arms_name, size_scale)
        save(state="completed", arms=arms["arms"])
    except BaseException as exc:
        save(state="failed", error=f"{type(exc).__name__}: {exc}"[:500])
        raise
    return status


@app.function(image=gen_image, gpu="T4", timeout=2 * 60 * 60, volumes={"/data": volume})
def measure_cost(trials: int = 5) -> dict:
    """Prefill and decode timings of the served model, from differences between vLLM generate calls."""
    import copy
    import statistics
    import time

    import numpy as np
    from transformers import AutoTokenizer

    from lenrank.gen import generate

    args = generate.build_parser().parse_args(gen_argv("/tmp/unused", 1.0))
    backend, reason = generate.init_backend(args, AutoTokenizer.from_pretrained(args.model))
    if backend.name != "vllm":
        raise RuntimeError(f"vLLM did not start: {reason}")
    rng = np.random.default_rng(0)

    def run(batch: int, prompt_len: int, new_tokens: int) -> float:
        """Seconds for `batch` fresh random prompts of prompt_len tokens that each produce exactly new_tokens."""
        params = copy.deepcopy(backend.base)
        params.n, params.seed = 1, None
        params.max_tokens = params.min_tokens = int(new_tokens)
        params.ignore_eos = True
        prompts = [{"prompt_token_ids": rng.integers(1000, 30000, prompt_len).tolist()} for _ in range(batch)]
        start = time.perf_counter()
        outs = backend.llm.generate(prompts, params, use_tqdm=False)
        seconds = time.perf_counter() - start
        if any(len(o.outputs[0].token_ids) != new_tokens for o in outs):
            raise RuntimeError("a response did not have the requested length")
        return seconds

    def median(batch: int, prompt_len: int, new_tokens: int) -> float:
        return statistics.median(run(batch, prompt_len, new_tokens) for _ in range(trials))

    for _ in range(3):  # warm up kernels and the allocator
        run(8, 512, 32)
    prefill_lengths, short, long = [128, 512, 1024, 2000], 16, 272
    prefill = {n: median(1, n, 1) for n in prefill_lengths}
    slope = float(np.polyfit(prefill_lengths, [prefill[n] for n in prefill_lengths], 1)[0])  # seconds per prompt token
    decode = {}
    for batch in (1, 8, 32):
        a, b = median(batch, 128, short), median(batch, 128, long)
        decode[batch] = {"seconds_short": a, "seconds_long": b, "step_seconds": (b - a) / (long - short)}
    result = {
        "model": MODEL, "gpu": "T4", "dtype": "float16", "trials": trials, "measured_utc": _now(),
        "prefill_seconds_one_request": {str(n): prefill[n] for n in prefill_lengths},
        "prefill_seconds_per_token": slope,
        "decode": {str(b): d for b, d in decode.items()},
        "recompute_cost_c": {str(b): slope / d["step_seconds"] for b, d in decode.items()},
        "note": "c = prefill seconds per token / seconds per decode step at that batch size; prefill is measured "
                "alone (one request, one new token), so interference with a running batch is not included",
    }
    _write_json(ROOT / "cost_measurement" / "result.json", result)
    volume.commit()
    return result


def launch(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--request", default="experiments/scale_launch.json")
    request = load_request(parser.parse_args(argv).request)
    with app.run(detach=True):
        calls = {}
        if "measure_cost" in request["actions"]:
            calls["measure_cost"] = measure_cost.spawn()
        if "generate" in request["actions"]:
            calls["generate"] = generate_scaled.spawn(request["gen_name"], request["arms_name"],
                                                      float(request["size_scale"]), int(request["shards"]))
        print(f"App: {app.get_dashboard_url()}\n" + "\n".join(f"{k}: {c.object_id}" for k, c in calls.items()), flush=True)


if __name__ == "__main__":
    launch()
