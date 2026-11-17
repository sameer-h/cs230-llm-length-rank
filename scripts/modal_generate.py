"""Run the existing Qwen generation pipeline on Modal and persist chunks to a Volume.

The Volume must contain the processed LMSYS splits at ``/data/processed``. Generated
chunks, prompt manifests, and throughput logs are written under ``/data/qwen_gen``.
"""
from __future__ import annotations

import argparse
import json

import modal

APP_NAME = "lenrank-qwen-generation"
VOLUME_NAME = "lenrank-qwen-data"
VOLUME_ROOT = "/data"
DATA_DIR = f"{VOLUME_ROOT}/processed"
OUT_DIR = f"{VOLUME_ROOT}/qwen_gen"

app = modal.App(APP_NAME)
volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True, version=2)

image = (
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


@app.function(
    image=image,
    gpu="T4",
    timeout=24 * 60 * 60,
    volumes={VOLUME_ROOT: volume},
)
def generate_remote(
    stages: str,
    model: str,
    max_tokens: int,
    max_model_len: int,
    max_prompt_tokens: int,
    gpu_mem: float,
    chunk_gens: int,
    chunk_prompts: int | None,
    seed: int,
    size_scale: float,
    limit_prompts: int | None,
) -> dict:
    from lenrank.gen import generate

    volume.reload()
    argv = [
        "--data_dir", DATA_DIR,
        "--out_dir", OUT_DIR,
        "--stage", *stages.split(),
        "--model", model,
        "--backend", "vllm",
        "--attention_backend", "TRITON_ATTN",
        "--max_tokens", str(max_tokens),
        "--max_model_len", str(max_model_len),
        "--max_prompt_tokens", str(max_prompt_tokens),
        "--gpu_mem", str(gpu_mem),
        "--chunk_gens", str(chunk_gens),
        "--seed", str(seed),
        "--size_scale", str(size_scale),
    ]
    if chunk_prompts is not None:
        argv.extend(["--chunk_prompts", str(chunk_prompts)])
    if limit_prompts is not None:
        argv.extend(["--limit_prompts", str(limit_prompts)])

    args = generate.build_parser().parse_args(argv)
    summary = generate.run(args, on_chunk_complete=lambda _path: volume.commit())
    volume.commit()
    return summary


@app.local_entrypoint()
def main(
    stages: str = "test",
    model: str = "Qwen/Qwen2.5-1.5B-Instruct",
    max_tokens: int = 2048,
    max_model_len: int = 4096,
    max_prompt_tokens: int = 2048,
    gpu_mem: float = 0.85,
    chunk_gens: int = 4000,
    chunk_prompts: int | None = None,
    seed: int = 0,
    size_scale: float = 1.0,
    limit_prompts: int | None = None,
) -> None:
    """Run one or more generation stages; pass stage names separated by spaces."""
    summary = generate_remote.remote(
        stages=stages,
        model=model,
        max_tokens=max_tokens,
        max_model_len=max_model_len,
        max_prompt_tokens=max_prompt_tokens,
        gpu_mem=gpu_mem,
        chunk_gens=chunk_gens,
        chunk_prompts=chunk_prompts,
        seed=seed,
        size_scale=size_scale,
        limit_prompts=limit_prompts,
    )
    print(json.dumps(summary, indent=2))


def launch(argv: list[str] | None = None) -> None:
    """Submit generation to a detached Modal app and exit without waiting."""
    parser = argparse.ArgumentParser(description="Launch Qwen generation on Modal in the background.")
    parser.add_argument("--stages", default="test", help="Stage names separated by spaces.")
    parser.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--max-tokens", type=int, default=2048)
    parser.add_argument("--max-model-len", type=int, default=4096)
    parser.add_argument("--max-prompt-tokens", type=int, default=2048)
    parser.add_argument("--gpu-mem", type=float, default=0.85)
    parser.add_argument("--chunk-gens", type=int, default=4000)
    parser.add_argument("--chunk-prompts", type=int)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--size-scale", type=float, default=1.0)
    parser.add_argument("--limit-prompts", type=int)
    args = parser.parse_args(argv)

    with app.run(detach=True):
        call = generate_remote.spawn(**vars(args))
        print(f"App: {app.get_dashboard_url()}", flush=True)
        print(f"Function call: {call.object_id}", flush=True)
        print(f"Logs: modal app logs {app.app_id} -f", flush=True)


if __name__ == "__main__":
    launch()
