"""Prepare complete experiment arms and cap diagnostics on the existing Modal Volume."""
from __future__ import annotations

import json
import uuid
from pathlib import Path

import modal

app = modal.App("lenrank-gaussian-prepare")
volume = modal.Volume.from_name("lenrank-qwen-data", create_if_missing=False, version=2)
image = (modal.Image.debian_slim(python_version="3.11")
         .pip_install("numpy>=1.24", "pandas>=2.0", "pyarrow>=14")
         .add_local_python_source("lenrank"))


@app.function(image=image, cpu=4, memory=16384, timeout=3600, volumes={"/data": volume})
def prepare_remote(output: str = "qwen_arms_v1") -> dict:
    from lenrank.gen.prepare_experiment import prepare

    if not output or Path(output).name != output or output in (".", ".."):
        raise ValueError("output must be a single directory name")
    volume.reload()
    final = Path("/data") / output
    if final.exists():
        raise FileExistsError(f"{final} already exists")
    staging = Path("/data") / f".{output}-{uuid.uuid4().hex}"
    report = prepare("/data/qwen_gen", "/data/processed", staging)
    staging.rename(final)
    volume.commit()
    return {"output": str(final), "arms": report["arms"]}


@app.local_entrypoint()
def main(output: str = "qwen_arms_v1") -> None:
    print(json.dumps(prepare_remote.remote(output), indent=2))
