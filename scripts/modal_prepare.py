"""Prepare LMSYS-Chat-1M on Modal and save the processed splits to a Volume."""
from __future__ import annotations

import json
import os
import uuid
from pathlib import Path

import modal

app = modal.App("lenrank-lmsys-prepare")
volume = modal.Volume.from_name("lenrank-qwen-data", create_if_missing=True, version=2)
volume_root = Path("/data")
image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "numpy>=1.24",
        "pandas>=2.0",
        "pyarrow>=14",
        "transformers>=4.40,<5",
        "huggingface_hub>=0.34,<1",
    )
    .add_local_python_source("lenrank")
)


@app.function(
    image=image,
    cpu=4,
    memory=16384,
    timeout=12 * 60 * 60,
    volumes={"/data": volume},
    secrets=[modal.Secret.from_name("huggingface-secret")],
)
def prepare_remote() -> dict:
    from lenrank.data import prepare

    volume.reload()
    if not os.environ.get("HF_TOKEN"):
        raise RuntimeError("Modal secret huggingface-secret must contain a nonempty HF_TOKEN")

    out = volume_root / "processed"
    if out.exists():
        raise FileExistsError(f"{out} already exists; refusing to overwrite the processed splits")

    files = prepare.resolve_input_files("hf", None)
    staging = volume_root / f".processed-{uuid.uuid4().hex}"
    stats = prepare.prepare(files, staging)
    staging.rename(out)
    volume.commit()
    return {"output_dir": str(out), "splits": stats["splits"], "funnel": stats["funnel"]}


@app.local_entrypoint()
def main() -> None:
    print(json.dumps(prepare_remote.remote(), indent=2))
