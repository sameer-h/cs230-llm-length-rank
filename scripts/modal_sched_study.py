"""Run the scheduling experiment on Modal.

    python -m scripts.modal_sched_study --request experiments/sched_launch.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import modal

app = modal.App("lenrank-sched-study")
volume = modal.Volume.from_name("lenrank-qwen-data", create_if_missing=False, version=2)
image = (modal.Image.debian_slim(python_version="3.11")
         .pip_install("torch>=2.2", "transformers>=4.40,<5", "huggingface_hub>=0.34,<1",
                      "numpy>=1.24", "pandas>=2.0", "pyarrow>=14", "scipy>=1.10",
                      "scikit-learn>=1.3", "matplotlib>=3.7", "tqdm>=4.65")
         .add_local_python_source("lenrank"))
ROOT = Path("/data")
WAIT_POLL_S = 60.0
_PREDICTORS: dict = {}


def _name(value: str) -> str:
    if not value or Path(value).name != value or value in (".", ".."):
        raise ValueError("directory names must be a single path component")
    return value


def _now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, sort_keys=True) + "\n")


def load_request(path: str | Path) -> dict:
    """Read the launch request."""
    request = json.loads(Path(path).read_text())
    _name(request["study"])
    for other in (request.get("wait_for") or {}).get("studies", []):
        _name(other)
    return request


def split_wait(request: dict) -> tuple[dict, dict | None]:
    """Split the request into the grid and what to wait for."""
    request = dict(request)
    return request, request.pop("wait_for", None)


def cell_name(cell: dict) -> str:
    return "rho%g-b%d-c%g-t%d-s%d" % (cell["rho"], cell["n_slots"], cell["prefill_cost"], cell["train_seed"],
                                       cell["sim_seed"])


def _predictors(request: dict, seed: int) -> dict:
    from lenrank import sched_study

    if seed not in _PREDICTORS:
        _PREDICTORS[seed] = sched_study.load_predictors(ROOT / "arm_runs", request["runs"], seed)
    return _PREDICTORS[seed]


def _export_inputs(request: dict, seed: int, path: Path) -> None:
    """Save what the simulator read for one training seed."""
    import numpy as np

    preds = _predictors(request, seed)
    arrays = {"prompt": preds["prompt"], "prompt_len": preds["frame"]["prompt_len"].to_numpy(),
              "resp_len": preds["frame"]["resp_len"].to_numpy()}
    for key, p in preds["pred"].items():
        for field, value in p.items():
            if field == "table":
                table = value.tail[:, :-1] - value.tail[:, 1:]
                arrays[f"{key}__support"] = value.x.astype(np.float32)
                arrays[f"{key}__table"] = table.astype(np.float32)
            elif field != "head":
                arrays[f"{key}__{field}"] = np.asarray(value, dtype=np.float32)
        probs = ROOT / "arm_runs" / f"{request['runs'][key]}-s{seed}" / "test_probs.npy"
        if probs.is_file():
            arrays[f"{key}__probs"] = np.load(probs)[preds["first"]]
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **arrays)


@app.function(image=image, cpu=1, memory=4096, timeout=2 * 60 * 60, volumes={"/data": volume}, max_containers=60)
def cell_remote(cell: dict, request: dict) -> dict:
    from lenrank import sched_study

    path = ROOT / "sched_studies" / _name(request["study"]) / "cells" / f"{cell_name(cell)}.json"
    if not _PREDICTORS:
        volume.reload()
    rows = sched_study.run_cell(_predictors(request, cell["train_seed"]), cell, request)
    _write_json(path, rows)
    volume.commit()
    return {"cell": cell_name(cell), "rows": len(rows)}


@app.function(image=image, cpu=2, memory=8192, timeout=24 * 60 * 60, volumes={"/data": volume})
def study_remote(request: dict, source: dict, wait: dict | None = None) -> dict:
    import pandas as pd

    from lenrank import sched_study
    from lenrank.remote_wait import wait_for_studies

    study_dir = ROOT / "sched_studies" / _name(request["study"])
    volume.reload()
    cells = sched_study.build_cells(request)
    saved = study_dir / "request.json"
    if saved.is_file() and json.loads(saved.read_text()) != request:
        raise ValueError(f"{request['study']} was launched with a different request; use a new study name")
    _write_json(saved, request)
    status = {"state": "running", "study": request["study"], "source": source, "started_utc": _now(),
              "cells": len(cells), "done": 0, "failures": []}

    def save(**changes) -> None:
        status.update(changes, updated_utc=_now())
        _write_json(study_dir / "status.json", status)
        volume.commit()

    def finished() -> int:
        return sum((study_dir / "cells" / f"{cell_name(c)}.json").is_file() for c in cells)

    try:
        if wait:
            save(state="waiting for predictors")
            wait_for_studies(ROOT / "arm_studies", wait["studies"], float(wait["hours"]), volume.reload, WAIT_POLL_S)
            save(state="running")
        todo = [c for c in cells if not (study_dir / "cells" / f"{cell_name(c)}.json").is_file()]
        save(done=len(cells) - len(todo))
        for seed in request["seeds"][:1]:
            _export_inputs(request, seed, study_dir / f"inputs_s{seed}.npz")
        results = cell_remote.map(todo, kwargs={"request": request}, order_outputs=False, return_exceptions=True)
        for k, result in enumerate(results, start=1):
            if isinstance(result, BaseException):
                status["failures"].append(f"{type(result).__name__}: {result}"[:300])
            if k % 20 == 0 or k == len(todo):
                volume.reload()
                save(done=finished())
        volume.reload()
        files = sorted((study_dir / "cells").glob("*.json"))
        wanted = {cell_name(c) for c in cells}
        rows = [row for f in files if f.stem in wanted for row in json.loads(f.read_text())]
        if not rows:
            raise RuntimeError("every cell failed")
        sched_study.analyze(pd.DataFrame(rows), study_dir / "analysis")
        save(state="completed" if not status["failures"] else "completed_with_failures", done=finished())
    except BaseException as exc:
        save(state="failed", error=f"{type(exc).__name__}: {exc}"[:500])
        raise
    return status


def source_info() -> dict:
    root = Path(__file__).resolve().parents[1]
    h = hashlib.sha256()
    for path in sorted((root / "lenrank").rglob("*.py")):
        h.update(str(path.relative_to(root)).encode())
        h.update(path.read_bytes())
    h.update(Path(__file__).read_bytes())
    revision = subprocess.run(["git", "rev-parse", "HEAD"], cwd=root, check=True, capture_output=True, text=True).stdout.strip()
    return {"git_revision": revision, "source_sha256": h.hexdigest()}


def launch(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--request", default="experiments/sched_launch.json")
    args = parser.parse_args(argv)
    request, wait = split_wait(load_request(args.request))
    with app.run(detach=True):
        call = study_remote.spawn(request, source_info(), wait)
        print(f"Study: {request['study']}\nApp: {app.get_dashboard_url()}\n"
              f"Function call: {call.object_id}\nLogs: modal app logs {app.app_id} -f", flush=True)


if __name__ == "__main__":
    launch()
