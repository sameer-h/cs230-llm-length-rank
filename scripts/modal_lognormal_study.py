"""Manual-only log-normal arm experiment. Without --launch, validate and print only."""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import re
import tempfile
import traceback
import zipfile
from pathlib import Path

import modal

from scripts import modal_arms_study as base

app = modal.App("lenrank-lognormal-study")
volume = base.volume
image = base.image.add_local_python_source("scripts")
ROOT = Path("/data")
DEFAULT_REQUEST = "experiments/lognormal_arms_launch.json"
POLICIES = ("exact_observations_full_support", "cap_aware")


def build_specs(request: dict) -> list[dict]:
    if request["heads"] != ["lognormal"] or request.get("include", []):
        raise ValueError("this isolated study accepts only lognormal and no included studies")
    policy = request.get("evaluation_policy", POLICIES[0])
    gpu = request.get("gpu", "T4")
    if policy not in POLICIES or gpu not in ("T4", "A10"):
        raise ValueError("unsupported evaluation policy or GPU")
    specs = base.build_specs({**request, "heads": ["gaussian"]})
    return [{**s, "head": "lognormal", "run_id": s["run_id"].replace("gaussian-", "lognormal-", 1),
             "evaluation_policy": policy, "gpu": gpu, "retain_checkpoints": True} for s in specs]


def load_request(path: str | Path) -> dict:
    request = json.loads(Path(path).read_text())
    keys = {"study", "heads", "arms", "seeds", "epochs", "patience", "max_train", "arms_name",
            "include", "data_sha256", "reference_pr"}
    optional = {"evaluation_policy", "gpu"}
    if not keys <= set(request) or set(request) - keys - optional:
        raise ValueError(f"request keys differ: missing={sorted(keys - set(request))}, "
                         f"extra={sorted(set(request) - keys - optional)}")
    base._name(request["study"])
    base._name(request["arms_name"])
    if not request["study"].startswith("lognormal-"):
        raise ValueError("use a separate study name starting with lognormal-")
    hashes = request["data_sha256"]
    if set(hashes) != {"train", "val", "test"} or set(hashes["train"]) != set(base.ARMS):
        raise ValueError("data_sha256 must pin all training arms and shared val/test files")
    if any(not isinstance(h, str) or not re.fullmatch(r"[a-f0-9]{64}", h)
           for h in [*hashes["train"].values(), hashes["val"], hashes["test"]]):
        raise ValueError("data_sha256 values must be SHA-256 hex strings")
    build_specs(request)
    return request


def verify_data(arms_dir: Path, arm: str, expected: dict) -> dict:
    report = base._verify_data(arms_dir, arm)
    pins = {"train": expected["train"][arm], "val": expected["val"], "test": expected["test"]}
    if report["cap"] != base.TRAINING["cap"] or report["output_sha256"][arm] != pins:
        raise ValueError(f"{arm}: data fingerprints differ from the pinned experiment")
    return report


def source_bundle(request_path: str | Path) -> tuple[dict, bytes]:
    root = Path(__file__).resolve().parents[1]
    paths = sorted((root / "lenrank").rglob("*.py")) + [Path(base.__file__), Path(__file__)]
    stream = io.BytesIO()
    with zipfile.ZipFile(stream, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for path in paths:
            archive.writestr(zipfile.ZipInfo(str(path.relative_to(root))), path.read_bytes())
        archive.writestr(zipfile.ZipInfo("request.json"), Path(request_path).read_bytes())
    data = stream.getvalue()
    source = base.source_info()
    source["source_sha256"] = hashlib.sha256(data).hexdigest()
    source["snapshot"] = "source.zip"
    return source, data


def verify_checkpoint_storage(study_dir: Path) -> None:
    """Check the trainer's atomic snapshot operations before reserving GPUs."""
    with tempfile.TemporaryDirectory(prefix=".checkpoint-probe-", dir=study_dir) as tmp:
        original, snapshot, latest = (Path(tmp) / name for name in ("original", "snapshot", "latest"))
        original.write_bytes(b"checkpoint storage preflight")
        os.link(original, snapshot)
        os.replace(original, latest)
        if snapshot.read_bytes() != latest.read_bytes():
            raise RuntimeError("checkpoint storage preflight failed")


@app.function(image=image, gpu="T4", cpu=2, memory=16384, timeout=3 * 60 * 60,
              volumes={"/data": volume}, max_containers=9)
def run_remote(spec: dict, study: str, arms_name: str, source: dict, fingerprints: dict) -> dict:
    from lenrank import eval_dist, train

    volume.reload()
    run_id = base._name(spec["run_id"])
    arms_dir = ROOT / base._name(arms_name)
    report = verify_data(arms_dir, spec["arm"], fingerprints)
    run_dir = ROOT / "arm_runs" / base._name(study) / run_id
    status_path = run_dir / "status.json"
    provenance = {"source": source, "arms_name": arms_name, "arm_sha256": report["output_sha256"][spec["arm"]],
                  "evaluation_policy": spec["evaluation_policy"], "gpu": spec["gpu"]}
    if run_dir.exists():
        if (json.loads((run_dir / "spec.json").read_text()) != spec
                or json.loads((run_dir / "provenance.json").read_text()) != provenance):
            raise ValueError(f"{run_id}: refusing to overwrite a run with different configuration/source/data")
        if status_path.exists() and json.loads(status_path.read_text())["state"] == "evaluated":
            return {"run_id": run_id, "state": "evaluated", "skipped": True}
    else:
        run_dir.mkdir(parents=True)
        base._write_json(run_dir / "spec.json", spec)
        base._write_json(run_dir / "provenance.json", provenance)
    checkpoint = run_dir / "training_checkpoint.pt"
    if not checkpoint.exists() and (run_dir / "epochs").exists():
        raise ValueError(f"{run_id}: epoch snapshots exist without resumable training state")
    running = {"state": "running", "started_utc": base._now(), "run_id": run_id}
    base._write_json(status_path, running)
    volume.commit()

    def publish(epoch: int) -> bool:
        base._write_json(status_path, {**running, "completed_epochs": epoch, "updated_utc": base._now()})
        volume.commit()
        return False

    try:
        argv = base.train_argv(spec, arms_dir / spec["arm"], run_dir.parent) + [
            "--save_model", "--lognormal_eval_policy", spec["evaluation_policy"]]
        result = train.main(argv, checkpoint_path=checkpoint, resume=checkpoint.exists(), on_epoch_complete=publish)
        for split in ("val", "test"):
            eval_dist.main(["--preds_dir", str(run_dir.parent), "--runs", run_id, "--split", split,
                            "--out_dir", str(run_dir / f"eval_{split}")])
        status = {"state": "evaluated", "finished_utc": base._now(), "selection": result["meta"]["selection"],
                  "completed_epochs": result["meta"]["selection"]["epochs_run"],
                  "train_time_s": result["meta"]["train_time_s"]}
    except BaseException as exc:
        base._write_json(status_path, {"state": "failed", "finished_utc": base._now(),
                                      "error": f"{type(exc).__name__}: {exc}",
                                      "traceback": traceback.format_exc()[-4000:]})
        volume.commit()
        raise
    base._write_json(status_path, status)
    volume.commit()
    return {"run_id": run_id, **status}


@app.function(image=image, cpu=4, memory=16384, timeout=60 * 60, volumes={"/data": volume})
def analyze_remote(study: str) -> dict:
    from lenrank.arms_study import analyze

    volume.reload()
    study = base._name(study)
    dest = ROOT / "arm_studies" / study / "analysis"
    result = analyze(ROOT / "arm_runs" / study, dest)
    volume.commit()
    return {"analysis": str(dest), "runs": len(result["per_run"])}


@app.function(image=image, cpu=1, timeout=12 * 60 * 60, volumes={"/data": volume})
def study_remote(request: dict, specs: list[dict], source: dict, snapshot: bytes) -> dict:
    volume.reload()
    study_dir = ROOT / "arm_studies" / base._name(request["study"])
    status_path = study_dir / "status.json"
    if status_path.exists():
        old = json.loads(status_path.read_text())
        if old.get("state") in ("running", "analyzing"):
            raise ValueError("study may already be active; confirm it has stopped before resubmitting")
        if (json.loads((study_dir / "request.json").read_text()) != request
                or old["source"] != source):
            raise ValueError("study already exists with different source or configuration; use a new name")
        if old["state"] == "completed":
            return old
    study_dir.mkdir(parents=True, exist_ok=True)
    (study_dir / "source.zip").write_bytes(snapshot)
    base._write_json(study_dir / "request.json", request)
    status = {"state": "running", "study": request["study"], "source": source,
              "started_utc": base._now(), "runs": [s["run_id"] for s in specs],
              "finished": [], "failures": {}, "evaluation_policy": request.get("evaluation_policy", POLICIES[0]),
              "gpu": request.get("gpu", "T4")}

    def save(**changes):
        status.update(changes, updated_utc=base._now())
        base._write_json(status_path, status)
        volume.commit()

    save()
    try:
        verify_checkpoint_storage(study_dir)
        for arm in dict.fromkeys(s["arm"] for s in specs):
            verify_data(ROOT / request["arms_name"], arm, request["data_sha256"])
        save(preflight="passed")
        worker = run_remote
        if "gpu" in request:
            worker = worker.with_options(gpu=request["gpu"], timeout=(4 if request["gpu"] == "A10" else 6) * 60 * 60)
        calls = {s["run_id"]: worker.spawn(s, request["study"], request["arms_name"], source, request["data_sha256"])
                 for s in specs}
        save(function_calls={name: call.object_id for name, call in calls.items()})
        for name, call in calls.items():
            try:
                call.get()
                status["finished"].append(name)
            except Exception as exc:
                status["failures"][name] = f"{type(exc).__name__}: {exc}"[:1000]
            save()
        if status["failures"]:
            raise RuntimeError(f"{len(status['failures'])} of {len(specs)} runs failed; see recorded failures")
        analysis = analyze_remote.spawn(request["study"])
        save(state="analyzing", analysis_call=analysis.object_id)
        result = analysis.get()
        if result["runs"] != len(specs):
            raise RuntimeError("analysis did not include every configured run")
        save(state="completed", analysis=result["analysis"])
    except BaseException as exc:
        save(state="failed", error=f"{type(exc).__name__}: {exc}"[:1000])
        raise
    return status


def launch(argv: list[str] | None = None) -> dict:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--request", default=DEFAULT_REQUEST)
    parser.add_argument("--launch", action="store_true", help="explicitly submit the validated study to Modal")
    args = parser.parse_args(argv)
    request = load_request(args.request)
    specs = build_specs(request)
    if not args.launch:
        result = {"submitted": False, "request": request, "specs": specs}
        print(json.dumps(result, indent=2))
        return result
    receipt = Path("results/arm_studies") / request["study"] / "launch.json"
    if receipt.exists():
        raise FileExistsError(f"launch receipt exists: {receipt}; inspect the existing study instead of submitting twice")
    receipt.parent.mkdir(parents=True, exist_ok=True)
    source, snapshot = source_bundle(args.request)
    with app.run(detach=True):
        call = study_remote.spawn(request, specs, source, snapshot)
        result = {"submitted": True, "study": request["study"], "runs": len(specs), "source": source,
                  "app_id": app.app_id, "app_url": app.get_dashboard_url(), "function_call_id": call.object_id,
                  "status_path": f"arm_studies/{request['study']}/status.json",
                  "submitted_utc": base._now()}
        base._write_json(receipt, result)
        print(json.dumps(result, indent=2), flush=True)
    return result


if __name__ == "__main__":
    launch()
