"""Launch reproducible Gaussian training or held-out evaluation on Modal."""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import uuid
from pathlib import Path

import modal

app = modal.App("lenrank-gaussian-experiment")
volume = modal.Volume.from_name("lenrank-qwen-data", create_if_missing=False, version=2)
image = (modal.Image.debian_slim(python_version="3.11")
         .pip_install("torch>=2.2", "transformers>=4.40,<5", "huggingface_hub>=0.34,<1",
                      "numpy>=1.24", "pandas>=2.0", "pyarrow>=14", "scipy>=1.10",
                      "scikit-learn>=1.3", "matplotlib>=3.7", "tqdm>=4.65")
         .add_local_python_source("lenrank"))
ROOT = Path("/data")
CONFIG_KEYS = {"arm", "encoder", "pooling", "dropout", "max_len", "batch_size", "learning_rate",
               "weight_decay", "warmup_frac", "grad_clip", "epochs", "seed", "precision", "gpu", "cap",
               "sigma_floor", "max_steps", "eval_every_steps"}


def validate_config(config: dict) -> None:
    missing, extra = CONFIG_KEYS - set(config), set(config) - CONFIG_KEYS - {"encoder_revision"}
    if missing or extra:
        raise ValueError(f"config keys differ: missing={missing}, extra={extra}")
    if "encoder_revision" in config and (not isinstance(config["encoder_revision"], str) or not config["encoder_revision"]):
        raise ValueError("encoder_revision must be a nonempty string")
    if config["arm"] not in ("arm_1x", "arm_4x", "arm_20x") or config["pooling"] not in ("mean", "cls"):
        raise ValueError("invalid arm or pooling")
    if config["precision"] not in ("auto", "fp32", "fp16", "bf16"):
        raise ValueError("invalid precision")
    if config["gpu"] != "T4":
        raise ValueError("this runner currently provisions only a T4")
    for key in ("max_len", "batch_size", "epochs", "learning_rate", "cap", "sigma_floor", "grad_clip"):
        if not isinstance(config[key], (int, float)) or not 0 < config[key] < float("inf"):
            raise ValueError(f"{key} must be positive and finite")
    if config["max_steps"] is not None and (not isinstance(config["max_steps"], int) or config["max_steps"] <= 0):
        raise ValueError("max_steps must be a positive integer or null")
    if config["eval_every_steps"] is not None and (not isinstance(config["eval_every_steps"], int) or config["eval_every_steps"] <= 0):
        raise ValueError("eval_every_steps must be a positive integer or null")
    if not 0 <= config["dropout"] < 1 or config["weight_decay"] < 0 or not 0 <= config["warmup_frac"] <= 1:
        raise ValueError("invalid dropout, weight decay or warmup fraction")


def _name(value: str) -> str:
    if not value or Path(value).name != value or value in (".", ".."):
        raise ValueError("directory names must be a single path component")
    return value


def _verify_data(arms_dir: Path, arm: str, splits: tuple[str, ...]) -> dict:
    from lenrank.gen.prepare_experiment import _sha256
    report = json.loads((arms_dir / "cap_report.json").read_text())
    for split in splits:
        if _sha256(arms_dir / arm / f"{split}.parquet") != report["output_sha256"][arm][split]:
            raise ValueError(f"{arm}/{split}: data fingerprint differs from preparation report")
    return report


@app.function(image=image, gpu="T4", timeout=24 * 60 * 60, volumes={"/data": volume})
def train_remote(config: dict, run_id: str, arms_name: str, source: dict, resume: bool = False) -> dict:
    from lenrank import eval_dist, train

    validate_config(config)
    run_id, arms_name = _name(run_id), _name(arms_name)
    volume.reload()
    arms_dir = ROOT / arms_name
    report = _verify_data(arms_dir, config["arm"], ("train", "val"))
    if report["cap"] != config["cap"]:
        raise ValueError("experiment cap differs from generation cap")
    run_dir = ROOT / "gaussian_runs" / run_id
    checkpoint_path = run_dir / "training_checkpoint.pt"
    if resume:
        saved_config = json.loads((run_dir / "config.json").read_text())
        provenance = json.loads((run_dir / "provenance.json").read_text())
        status = json.loads((run_dir / "status.json").read_text())
        if status["state"] not in ("running", "failed", "interrupted", "stopping"):
            raise ValueError(f"{run_id} cannot be resumed from state {status['state']}")
        if (saved_config != config or provenance["arms_name"] != arms_name
                or provenance["arm_sha256"] != report["output_sha256"][config["arm"]]
                or provenance["source"]["source_sha256"] != source["source_sha256"]):
            raise ValueError("configuration, data or source differs from the original run")
        if not checkpoint_path.is_file():
            raise FileNotFoundError(f"{run_id} has no epoch checkpoint")
    else:
        run_dir.mkdir(parents=True, exist_ok=False)
        (run_dir / "config.json").write_text(json.dumps(config, indent=2))
        (run_dir / "provenance.json").write_text(json.dumps(
            {"source": source, "arm_sha256": report["output_sha256"][config["arm"]],
             "arms_name": arms_name, "cap_counts": report["arms"][config["arm"]]}, indent=2))
    (run_dir / "status.json").write_text(json.dumps({"state": "running"}))
    volume.commit()
    try:
        argv = ["--data_dir", str(arms_dir / config["arm"]), "--models", "qwen2.5-1.5b-instruct",
                "--loss", "gaussian", "--encoder", config["encoder"], "--pooling", config["pooling"],
                "--dropout", str(config["dropout"]), "--max_len", str(config["max_len"]),
                "--batch_size", str(config["batch_size"]), "--lr", str(config["learning_rate"]),
                "--weight_decay", str(config["weight_decay"]), "--warmup_frac", str(config["warmup_frac"]),
                "--grad_clip", str(config["grad_clip"]), "--epochs", str(config["epochs"]),
                "--seed", str(config["seed"]), "--precision", config["precision"], "--cap", str(config["cap"]),
                "--gaussian_sigma_floor", str(config["sigma_floor"]), "--run_name", run_id,
                "--out_dir", str(run_dir.parent), "--validation_only", "--save_model", "--eval_every_epoch"]
        if config["max_steps"] is not None:
            argv += ["--max_steps", str(config["max_steps"])]
        if config.get("encoder_revision"):
            argv += ["--encoder_revision", config["encoder_revision"]]
        if config["eval_every_steps"] is not None:
            argv += ["--eval_every_steps", str(config["eval_every_steps"])]
        def persist_epoch(epoch: int) -> bool:
            (run_dir / "status.json").write_text(json.dumps({"state": "running", "completed_epochs": epoch}))
            volume.commit()
            volume.reload()
            stop_request = ROOT / "gaussian_stop_requests" / f"{run_id}.json"
            if stop_request.is_file():
                stop_request.unlink()
                (run_dir / "status.json").write_text(json.dumps({"state": "stopping", "completed_epochs": epoch}))
                volume.commit()
                return True
            return False

        train.main(argv, on_epoch_complete=persist_epoch, checkpoint_path=checkpoint_path, resume=resume)
        eval_dist.main(["--preds_dir", str(run_dir.parent), "--runs", run_id, "--split", "val",
                        "--cap", str(config["cap"]), "--out_dir", str(run_dir / "eval_val")])
        (run_dir / "status.json").write_text(json.dumps({"state": "trained"}))
        volume.commit()
    except Exception as exc:
        (run_dir / "status.json").write_text(json.dumps({"state": "failed", "error": str(exc)}))
        volume.commit()
        raise
    return {"run_dir": str(run_dir), "state": "trained"}


@app.function(image=image, gpu="T4", timeout=4 * 60 * 60, volumes={"/data": volume})
def test_remote(run_id: str, source: dict) -> dict:
    from lenrank import eval_dist
    from lenrank.predict_gaussian import predict_split

    run_id = _name(run_id)
    volume.reload()
    run_dir = ROOT / "gaussian_runs" / run_id
    status = json.loads((run_dir / "status.json").read_text())
    if status["state"] != "trained":
        raise ValueError(f"{run_id} is not a trained, unevaluated run")
    config = json.loads((run_dir / "config.json").read_text())
    provenance = json.loads((run_dir / "provenance.json").read_text())
    if source["source_sha256"] != provenance["source"]["source_sha256"]:
        raise ValueError("source differs from training; use the recorded code before evaluating")
    arms_dir = ROOT / _name(provenance["arms_name"])
    report = _verify_data(arms_dir, config["arm"], ("test",))
    if report["output_sha256"][config["arm"]]["test"] != provenance["arm_sha256"]["test"]:
        raise ValueError("test split changed since training")
    try:
        predict_split(run_dir, arms_dir / config["arm"], "test")
        eval_dist.main(["--preds_dir", str(run_dir.parent), "--runs", run_id, "--split", "test",
                        "--cap", str(config["cap"]), "--out_dir", str(run_dir / "eval_test")])
        (run_dir / "status.json").write_text(json.dumps({"state": "evaluated"}))
        volume.commit()
    except Exception as exc:
        (run_dir / "status.json").write_text(json.dumps({"state": "test_failed", "error": str(exc)}))
        volume.commit()
        raise
    return {"run_dir": str(run_dir), "state": "evaluated"}


@app.function(image=image, gpu="T4", timeout=24 * 60 * 60, volumes={"/data": volume})
def train_and_test_remote(config: dict, run_id: str, arms_name: str, source: dict, resume: bool = False) -> dict:
    result = train_remote.local(config, run_id, arms_name, source, resume)
    if result["state"] != "trained":
        return result
    return test_remote.local(run_id, source)


@app.function(image=image, gpu="T4", timeout=24 * 60 * 60, volumes={"/data": volume})
def resume_remote(run_id: str, source: dict) -> dict:
    volume.reload()
    run_dir = ROOT / "gaussian_runs" / _name(run_id)
    config = json.loads((run_dir / "config.json").read_text())
    provenance = json.loads((run_dir / "provenance.json").read_text())
    return train_and_test_remote.local(config, run_id, provenance["arms_name"], source, True)


@app.function(image=image, timeout=60, volumes={"/data": volume})
def request_stop_remote(run_id: str) -> dict:
    volume.reload()
    run_id = _name(run_id)
    status = json.loads((ROOT / "gaussian_runs" / run_id / "status.json").read_text())
    if status["state"] != "running":
        raise ValueError(f"{run_id} is not running")
    path = ROOT / "gaussian_stop_requests" / f"{run_id}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"run_id": run_id}))
    volume.commit()
    return {"run_id": run_id, "state": "stop_requested"}


@app.function(image=image, gpu="T4", timeout=4 * 60 * 60, volumes={"/data": volume})
def compare_batch_remote(run_ids: dict, output: str, arms_name: str) -> dict:
    from lenrank.compare_gaussian import compare

    volume.reload()
    final = ROOT / "gaussian_comparisons" / _name(output)
    if final.exists():
        raise FileExistsError(f"refusing to overwrite {final}")
    final.parent.mkdir(parents=True, exist_ok=True)
    staging = final.parent / f".{output}-{uuid.uuid4().hex}"
    compare(ROOT / "gaussian_runs", ROOT / _name(arms_name), run_ids, staging)
    staging.rename(final)
    volume.commit()
    return {"output": str(final)}


@app.function(image=image, cpu=1, timeout=24 * 60 * 60, volumes={"/data": volume})
def batch_remote(configs: dict, batch_id: str, arms_name: str, source: dict) -> dict:
    batch_id, arms_name = _name(batch_id), _name(arms_name)
    if set(configs) != {"arm_1x", "arm_4x", "arm_20x"}:
        raise ValueError("batch needs the 1x, 4x and 20x arms")
    for arm, config in configs.items():
        validate_config(config)
        if config["arm"] != arm:
            raise ValueError(f"{arm} config names a different arm")
    volume.reload()
    batch_dir = ROOT / "gaussian_batches" / batch_id
    batch_dir.mkdir(parents=True, exist_ok=False)
    run_ids = {arm: f"{batch_id}-{arm.removeprefix('arm_')}" for arm in configs}
    status = {"state": "launching", "run_ids": run_ids}
    (batch_dir / "status.json").write_text(json.dumps(status, indent=2))
    volume.commit()
    try:
        calls = {arm: train_and_test_remote.spawn(config, run_ids[arm], arms_name, source)
                 for arm, config in configs.items()}
        status.update(state="running", function_calls={arm: call.object_id for arm, call in calls.items()})
        (batch_dir / "status.json").write_text(json.dumps(status, indent=2))
        volume.commit()
        failures = {}
        for arm, call in calls.items():
            try:
                result = call.get()
                if result["state"] != "evaluated":
                    failures[arm] = f"did not complete evaluation: {result}"
            except Exception as exc:
                failures[arm] = f"{type(exc).__name__}: {exc}"
            if failures:
                volume.reload()
                status.update(state="running_with_failures", failures=failures.copy())
                (batch_dir / "status.json").write_text(json.dumps(status, indent=2))
                volume.commit()
        if failures:
            raise RuntimeError(f"batch arms failed: {failures}")
        comparison = compare_batch_remote.spawn(run_ids, batch_id, arms_name)
        status.update(state="comparing", comparison_call=comparison.object_id)
        volume.reload()
        (batch_dir / "status.json").write_text(json.dumps(status, indent=2))
        volume.commit()
        result = comparison.get()
        volume.reload()
        status.update(state="completed", comparison=result["output"])
        (batch_dir / "status.json").write_text(json.dumps(status, indent=2))
        volume.commit()
    except Exception as exc:
        volume.reload()
        status.update(state="failed", error=f"{type(exc).__name__}: {exc}")
        (batch_dir / "status.json").write_text(json.dumps(status, indent=2))
        volume.commit()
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
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["train", "test", "resume", "stop"])
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--config", default="experiments/gaussian_20x.json")
    parser.add_argument("--arms-name", default="qwen_arms_v1")
    args = parser.parse_args(argv)
    if args.action == "train":
        config = json.loads(Path(args.config).read_text())
        validate_config(config)
    with app.run(detach=True):
        if args.action == "train":
            call = train_remote.spawn(config, args.run_id, args.arms_name, source_info())
        elif args.action == "test":
            call = test_remote.spawn(args.run_id, source_info())
        elif args.action == "resume":
            call = resume_remote.spawn(args.run_id, source_info())
        else:
            call = request_stop_remote.spawn(args.run_id)
        print(f"App: {app.get_dashboard_url()}\nFunction call: {call.object_id}\n"
              f"Logs: modal app logs {app.app_id} -f", flush=True)


if __name__ == "__main__":
    launch()
