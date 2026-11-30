"""Compare existing Gaussian arm runs on the Modal Volume."""
from __future__ import annotations

import argparse
import uuid
from pathlib import Path

import modal

app = modal.App("lenrank-gaussian-compare")
ROOT = Path("/data")
volume = modal.Volume.from_name("lenrank-qwen-data", create_if_missing=False, version=2)
image = (modal.Image.debian_slim(python_version="3.11")
         .pip_install("torch>=2.2", "transformers>=4.40,<5", "huggingface_hub>=0.34,<1",
                      "numpy>=1.24", "pandas>=2.0", "pyarrow>=14", "scipy>=1.10",
                      "scikit-learn>=1.3", "matplotlib>=3.7", "tqdm>=4.65")
         .add_local_python_source("lenrank"))


def _name(value: str) -> str:
    if not value or Path(value).name != value or value in (".", ".."):
        raise ValueError("directory names must be a single path component")
    return value


@app.function(image=image, gpu="T4", timeout=4 * 60 * 60, volumes={"/data": volume})
def compare_remote(run_1x: str, run_4x: str, run_20x: str, output: str, arms_name: str) -> dict:
    from lenrank.compare_gaussian import compare

    volume.reload()
    run_ids = {"arm_1x": _name(run_1x), "arm_4x": _name(run_4x), "arm_20x": _name(run_20x)}
    final = ROOT / "gaussian_comparisons" / _name(output)
    if final.exists():
        raise FileExistsError(f"refusing to overwrite {final}")
    final.parent.mkdir(parents=True, exist_ok=True)
    staging = final.parent / f".{output}-{uuid.uuid4().hex}"
    result = compare(ROOT / "gaussian_runs", ROOT / _name(arms_name), run_ids, staging)
    staging.rename(final)
    volume.commit()
    return {"output": str(final), "rows": result.to_dict(orient="records")}


def launch(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-1x", required=True)
    parser.add_argument("--run-4x", required=True)
    parser.add_argument("--run-20x", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--arms-name", default="qwen_arms_v1")
    args = parser.parse_args(argv)
    with app.run(detach=True):
        call = compare_remote.spawn(args.run_1x, args.run_4x, args.run_20x, args.output, args.arms_name)
        print(f"App: {app.get_dashboard_url()}\nFunction call: {call.object_id}\n"
              f"Logs: modal app logs {app.app_id} -f", flush=True)


if __name__ == "__main__":
    launch()
