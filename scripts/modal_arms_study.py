"""Run the equal-budget arm study on Modal: every head on every arm, several seeds each.

One study trains lenrank.train once per (head, arm, seed) with the same hyperparameters,
picks each run's epoch by validation CRPS (--select_best val_crps, with early stopping), scores
the selected weights once on the shared test set and then compares arms and heads with
lenrank.arms_study. Everything lives on the lenrank-qwen-data Volume:

    /data/arm_runs/<study>/<head>-<arm>-s<seed>/   predictions, logs, eval_val/, eval_test/, status.json
                                                   (a run trains on the container's disk and is copied
                                                   here when it finishes, without per-epoch snapshots)
    /data/arm_studies/<study>/status.json          progress of the whole study
    /data/arm_studies/<study>/analysis/            per_run.csv, summary.md, pairwise.csv, ...

Launch from the repository root (detached; the local process exits once the study is submitted):

    python -m scripts.modal_arms_study --request experiments/arms_launch.json

The request file names the study and its grid, see load_request. Relaunching the same study
skips runs that already finished and repeats the rest, so a failed or interrupted study can be
resumed by submitting the same request again; never submit a study while it is still running.
With "action": "analyze" only the comparison is recomputed; "diagnose" writes the tables for the
diagnostic figures (training loss per epoch, length distributions) to
/data/arm_studies/<study>/diagnostics/. The arms come from
scripts/modal_gaussian_prepare.py (/data/qwen_arms_v1) and each run checks their fingerprints
against that preparation report before training.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import tempfile
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

import modal

app = modal.App("lenrank-arms-study")
volume = modal.Volume.from_name("lenrank-qwen-data", create_if_missing=False, version=2)
# Same packages as scripts/modal_gaussian_train.py so Modal reuses that image.
image = (modal.Image.debian_slim(python_version="3.11")
         .pip_install("torch>=2.2", "transformers>=4.40,<5", "huggingface_hub>=0.34,<1",
                      "numpy>=1.24", "pandas>=2.0", "pyarrow>=14", "scipy>=1.10",
                      "scikit-learn>=1.3", "matplotlib>=3.7", "tqdm>=4.65")
         .add_local_python_source("lenrank"))
ROOT = Path("/data")
HEADS = ("dist", "l1", "gaussian", "tie", "listmle")
RANK_HEADS = ("listmle",)  # scores only: epochs are picked by validation tau and there is no CRPS to report
ARMS = ("arm_1x", "arm_4x", "arm_20x")
MODEL_TAG = "qwen2.5-1.5b-instruct"
# Hyperparameters shared by every run: the milestone's settings (scripts/run_milestone.sh) with the
# encoder revision pinned as in experiments/gaussian_1x.json.
TRAINING = {"encoder": "distilbert-base-uncased", "encoder_revision": "12040accade4e8a0f71eabdb258fecc2e7e948be",
            "pooling": "mean", "dropout": 0.1, "max_len": 512, "batch_size": 32, "learning_rate": 3e-5,
            "weight_decay": 0.01, "warmup_frac": 0.06, "grad_clip": 1.0, "precision": "auto", "cap": 2048, "n_bins": 64}
REQUEST_KEYS = {"action", "study", "heads", "arms", "seeds", "epochs", "patience", "max_train", "arms_name", "include",
                "wait_hours", "overrides"}
# Training settings a study may change for an ablation, with the range each must stay in.
OVERRIDES = {"dropout": (0.0, 0.95), "encoder_dropout": (0.0, 0.95), "learning_rate": (1e-7, 1e-2),
             "weight_decay": (0.0, 1.0)}
WAIT_POLL_S = 60.0


def _name(value: str) -> str:
    if not value or Path(value).name != value or value in (".", ".."):
        raise ValueError("directory names must be a single path component")
    return value


def _now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def load_request(path: str | Path) -> dict:
    """Read and check a launch request.

    Keys: study (directory name), heads (subset of HEADS), arms (e.g. ["1x", "4x", "20x"]),
    seeds, epochs (the most a run trains; the learning-rate schedule spans them), patience
    (epochs without a better validation CRPS before a run stops) and optionally action
    ("launch", the default, or "analyze"), max_train (rows per arm, for smoke tests only),
    arms_name (prepared arms directory on the Volume, default qwen_arms_v1), include (other
    studies whose finished runs join this study's comparison, e.g. a baseline trained separately)
    and wait_hours (how long to wait for the arms directory if it is still being built).
    """
    request = {"action": "launch", "max_train": None, "arms_name": "qwen_arms_v1", "include": [], "wait_hours": 0,
               "overrides": {}, **json.loads(Path(path).read_text())}
    missing, extra = REQUEST_KEYS - set(request), set(request) - REQUEST_KEYS
    if missing or extra:
        raise ValueError(f"request keys differ: missing={sorted(missing)}, extra={sorted(extra)}")
    if request["action"] not in ("launch", "analyze", "diagnose"):
        raise ValueError("action must be launch, analyze or diagnose")
    _name(request["study"]), _name(request["arms_name"])
    if not isinstance(request["include"], list) or request["study"] in request["include"]:
        raise ValueError("include must be a list of other study names")
    for other in request["include"]:
        _name(other)
    if not isinstance(request["wait_hours"], (int, float)) or request["wait_hours"] < 0:
        raise ValueError("wait_hours must be a number of hours, zero or more")
    return request


def build_specs(request: dict) -> list[dict]:
    """One training spec per (head, arm, seed); they differ only in those three fields."""
    heads, seeds = list(request["heads"]), list(request["seeds"])
    arms = [a if a.startswith("arm_") else f"arm_{a}" for a in request["arms"]]
    if not heads or not arms or not seeds or len(set(heads)) != len(heads) or len(set(arms)) != len(arms) or len(set(seeds)) != len(seeds):
        raise ValueError("heads, arms and seeds must be non-empty and free of repeats")
    if set(heads) - set(HEADS) or set(arms) - set(ARMS):
        raise ValueError(f"heads must be among {HEADS} and arms among {ARMS}")
    if any(not isinstance(s, int) or isinstance(s, bool) or s < 0 for s in seeds):
        raise ValueError("seeds must be non-negative integers")
    epochs, patience, max_train = request["epochs"], request["patience"], request["max_train"]
    if not isinstance(epochs, int) or epochs < 1 or not isinstance(patience, int) or patience < 1:
        raise ValueError("epochs and patience must be positive integers")
    if max_train is not None and (not isinstance(max_train, int) or max_train < 1):
        raise ValueError("max_train must be a positive integer or null")
    overrides = dict(request.get("overrides") or {})
    for key, value in overrides.items():
        low, high = OVERRIDES.get(key, (1.0, 0.0))
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not low <= value <= high:
            raise ValueError(f"overrides may set {sorted(OVERRIDES)} within their ranges, got {key}={value!r}")
    return [{**TRAINING, **overrides, "head": head, "arm": arm, "seed": seed, "epochs": epochs, "patience": patience,
             "max_train": max_train, "run_id": f"{head}-{arm.removeprefix('arm_')}-s{seed}"}
            for head in heads for arm in arms for seed in seeds]


def train_argv(spec: dict, data_dir: str | Path, out_dir: str | Path) -> list[str]:
    argv = ["--data_dir", str(data_dir), "--models", MODEL_TAG, "--loss", spec["head"],
            "--encoder", spec["encoder"], "--encoder_revision", spec["encoder_revision"],
            "--pooling", spec["pooling"], "--dropout", str(spec["dropout"]), "--max_len", str(spec["max_len"]),
            "--batch_size", str(spec["batch_size"]), "--lr", str(spec["learning_rate"]),
            "--weight_decay", str(spec["weight_decay"]), "--warmup_frac", str(spec["warmup_frac"]),
            "--grad_clip", str(spec["grad_clip"]), "--epochs", str(spec["epochs"]), "--seed", str(spec["seed"]),
            "--precision", spec["precision"], "--cap", str(spec["cap"]), "--n_bins", str(spec["n_bins"]),
            "--select_best", "val_tau" if spec["head"] in RANK_HEADS else "val_crps", "--patience", str(spec["patience"]),
            "--run_name", spec["run_id"], "--out_dir", str(out_dir), "--no_progress"]
    if spec["max_train"] is not None:
        argv += ["--max_train", str(spec["max_train"])]
    if spec.get("encoder_dropout") is not None:
        argv += ["--encoder_dropout", str(spec["encoder_dropout"])]
    if spec["head"] == "dist":
        argv.append("--save_model")  # the scheduling experiments reuse the distribution head
    return argv


def _verify_data(arms_dir: Path, arm: str) -> dict:
    from lenrank.gen.prepare_experiment import _sha256

    report = json.loads((arms_dir / "cap_report.json").read_text())
    for split in ("train", "val", "test"):
        if _sha256(arms_dir / arm / f"{split}.parquet") != report["output_sha256"][arm][split]:
            raise ValueError(f"{arm}/{split}: data fingerprint differs from the preparation report")
    return report


def _write_json(path: Path, obj: dict) -> None:
    path.write_text(json.dumps(obj, indent=2, default=str))


# A10G: with four times the training rows a run takes about 2.5 hours on a T4.
@app.function(image=image, gpu="A10G", timeout=6 * 60 * 60, volumes={"/data": volume}, max_containers=9)
def run_remote(spec: dict, study: str, arms_name: str, source: dict) -> dict:
    from lenrank import eval_dist, train

    study, arms_name, name = _name(study), _name(arms_name), _name(spec["run_id"])
    volume.reload()
    arms_dir = ROOT / arms_name
    report = _verify_data(arms_dir, spec["arm"])
    if report["cap"] != spec["cap"]:
        raise ValueError("training cap differs from the generation cap")
    runs_dir = ROOT / "arm_runs" / study
    run_dir = runs_dir / name
    status_path = run_dir / "status.json"
    if status_path.is_file() and json.loads(status_path.read_text()).get("state") == "evaluated":
        if json.loads((run_dir / "spec.json").read_text()) != spec:
            raise ValueError(f"{name} already finished with a different configuration")
        return {"run_id": name, "state": "evaluated", "skipped": True}
    if run_dir.exists():
        shutil.rmtree(run_dir)  # an unfinished attempt; start over
    run_dir.mkdir(parents=True)
    _write_json(run_dir / "spec.json", spec)
    _write_json(run_dir / "provenance.json", {"source": source, "arms_name": arms_name,
                                              "arm_sha256": report["output_sha256"][spec["arm"]]})
    running = {"state": "running", "started_utc": _now()}
    _write_json(status_path, running)
    volume.commit()
    scratch = Path(tempfile.mkdtemp(prefix="arm-run-"))

    def publish_progress(epoch: int) -> bool:
        for log in ("train_log.csv", "val_history.csv"):
            if (scratch / name / log).exists():
                shutil.copy2(scratch / name / log, run_dir / log)
        _write_json(status_path, {**running, "completed_epochs": epoch})
        volume.commit()
        return False  # never asks training to stop

    try:
        result = train.main(train_argv(spec, arms_dir / spec["arm"], scratch), on_epoch_complete=publish_progress)
        for split in () if spec["head"] in RANK_HEADS else ("val", "test"):
            eval_dist.main(["--preds_dir", str(scratch), "--runs", name, "--split", split,
                            "--cap", str(spec["cap"]), "--out_dir", str(scratch / name / f"eval_{split}")])
        shutil.copytree(scratch / name, run_dir, dirs_exist_ok=True, ignore=shutil.ignore_patterns("epochs"))
        status = {"state": "evaluated", "finished_utc": _now(), "selection": result["meta"]["selection"],
                  "train_time_s": result["meta"]["train_time_s"]}
    except BaseException as exc:
        _write_json(status_path, {"state": "failed", "finished_utc": _now(), "error": f"{type(exc).__name__}: {exc}",
                                  "traceback": traceback.format_exc()[-4000:]})
        volume.commit()
        raise
    _write_json(status_path, status)
    volume.commit()
    return {"run_id": name, **status}


@app.function(image=image, cpu=4, memory=16384, timeout=60 * 60, volumes={"/data": volume})
def analyze_remote(study: str, cap: float = 2048, include: tuple[str, ...] = ()) -> dict:
    from lenrank.arms_study import analyze

    study = _name(study)
    volume.reload()
    final = ROOT / "arm_studies" / study / "analysis"
    staging = final.with_name(".analysis-staging")
    for path in (staging, final):
        if path.exists():
            shutil.rmtree(path)
    staging.parent.mkdir(parents=True, exist_ok=True)
    result = analyze([ROOT / "arm_runs" / _name(s) for s in (study, *include)], staging, cap)
    staging.rename(final)
    volume.commit()
    return {"analysis": str(final), "runs": int(len(result["per_run"]))}


@app.function(image=image, cpu=0.25, timeout=24 * 60 * 60, volumes={"/data": volume})
def analyze_later_remote(study: str, cap: float, include: tuple[str, ...], wait_hours: float) -> dict:
    """The joint analysis, once this study and every study it includes have finished."""
    from lenrank.remote_wait import wait_for_studies

    volume.reload()
    wait_for_studies(ROOT / "arm_studies", [_name(s) for s in (study, *include)], wait_hours, volume.reload, WAIT_POLL_S)
    return analyze_remote.remote(study, cap, tuple(include))


@app.function(image=image, cpu=2, memory=8192, timeout=30 * 60, volumes={"/data": volume})
def diagnose_remote(study: str, cap: float = 2048, include: tuple[str, ...] = (), arms_name: str = "qwen_arms_v1") -> dict:
    from lenrank.arms_study import diagnostics

    study = _name(study)
    volume.reload()
    out = ROOT / "arm_studies" / study / "diagnostics"
    tables = diagnostics([ROOT / "arm_runs" / _name(s) for s in (study, *include)], ROOT / _name(arms_name), out, cap,
                         TRAINING["n_bins"])
    volume.commit()
    return {"diagnostics": str(out), "runs": int(tables["train_loss"].groupby(["head", "arm", "seed"]).ngroups)}


@app.function(image=image, cpu=1, timeout=24 * 60 * 60, volumes={"/data": volume})
def study_remote(specs: list[dict], study: str, arms_name: str, source: dict, include: tuple[str, ...] = (),
                 wait_hours: float = 0.0) -> dict:
    study, arms_name = _name(study), _name(arms_name)
    volume.reload()
    study_dir = ROOT / "arm_studies" / study
    study_dir.mkdir(parents=True, exist_ok=True)
    status = {"state": "running", "study": study, "arms_name": arms_name, "source": source, "include": list(include),
              "started_utc": _now(),
              "runs": [spec["run_id"] for spec in specs], "finished": [], "failures": {}}

    def save(**changes) -> None:
        status.update(changes, updated_utc=_now())
        _write_json(study_dir / "status.json", status)
        volume.commit()

    save()
    try:
        if wait_hours:  # the arms may still be on their way (a generation job writes them when it finishes)
            report, deadline = ROOT / arms_name / "cap_report.json", time.monotonic() + 3600 * wait_hours
            while not report.exists() and time.monotonic() < deadline:
                if status["state"] != "waiting for arms":
                    save(state="waiting for arms")
                time.sleep(WAIT_POLL_S)
                volume.reload()
            if not report.exists():
                raise FileNotFoundError(f"{report.parent} did not appear within {wait_hours} hours")
            save(state="running")
        calls = {spec["run_id"]: run_remote.spawn(spec, study, arms_name, source) for spec in specs}
        save(function_calls={name: call.object_id for name, call in calls.items()})
        for name, call in calls.items():
            try:
                call.get()
                status["finished"].append(name)
            except Exception as exc:
                status["failures"][name] = f"{type(exc).__name__}: {exc}"[:500]
            save()
        if not status["finished"]:
            raise RuntimeError("every run failed")
        done = "completed" if not status["failures"] else "completed_with_failures"
        if all(spec["head"] in RANK_HEADS for spec in specs):
            save(state=done)
            return status
        analysis = analyze_remote.spawn(study, specs[0]["cap"], tuple(include))
        save(state="analyzing", analysis_call=analysis.object_id)
        result = analysis.get()
        save(state=done, analysis=result["analysis"])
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
    dirty = bool(subprocess.run(["git", "status", "--porcelain", "--", "lenrank", "scripts"], cwd=root, check=True,
                                capture_output=True, text=True).stdout.strip())
    return {"git_revision": revision, "uncommitted_changes": dirty, "source_sha256": h.hexdigest()}


def launch(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--request", default="experiments/arms_launch.json")
    args = parser.parse_args(argv)
    request = load_request(args.request)
    specs = build_specs(request)
    with app.run(detach=True):
        if request["action"] == "analyze" and request["wait_hours"]:
            call = analyze_later_remote.spawn(request["study"], TRAINING["cap"], tuple(request["include"]),
                                              float(request["wait_hours"]))
        elif request["action"] == "analyze":
            call = analyze_remote.spawn(request["study"], TRAINING["cap"], tuple(request["include"]))
        elif request["action"] == "diagnose":
            call = diagnose_remote.spawn(request["study"], TRAINING["cap"], tuple(request["include"]), request["arms_name"])
        else:
            call = study_remote.spawn(specs, request["study"], request["arms_name"], source_info(),
                                      tuple(request["include"]), float(request["wait_hours"]))
        print(f"Study: {request['study']} ({request['action']}, {len(specs)} runs)\nApp: {app.get_dashboard_url()}\n"
              f"Function call: {call.object_id}\nLogs: modal app logs {app.app_id} -f", flush=True)


if __name__ == "__main__":
    launch()
