"""Submit independent cap-aware training runs; scheduling is an explicit separate step."""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import traceback
from pathlib import Path

import modal

app = modal.App("lenrank-cap-experiments")
volume = modal.Volume.from_name("lenrank-qwen-data", create_if_missing=False, version=2)
image = (modal.Image.debian_slim(python_version="3.11")
         .pip_install("torch>=2.2", "transformers>=4.40,<5", "huggingface_hub>=0.34,<1",
                      "numpy>=1.24", "pandas>=2.0", "pyarrow>=14", "scipy>=1.10",
                      "scikit-learn>=1.3", "matplotlib>=3.7", "tqdm>=4.65")
         .add_local_python_source("lenrank"))
ROOT = Path("/data")
MODEL = "qwen2.5-1.5b-instruct"


def _name(value):
    if not isinstance(value, str) or not value or Path(value).name != value or value in (".", ".."):
        raise ValueError("names must be single path components")
    return value


def load_request(path):
    request = json.loads(Path(path).read_text())
    for key in ("study", "arms_name", "arm"):
        _name(request[key])
    if request["arm"] != "arm_1x" or set(request["heads"]) != {"gaussian_censored", "lognormal_censored"}:
        raise ValueError("this experiment requires both censored heads on arm_1x")
    if request["seeds"] != [0, 1, 2] or request["cap"] != 2048:
        raise ValueError("this experiment requires seeds 0/1/2 and cap 2048")
    return request


def run_specs(request):
    return [{**request, **settings, "head": head, "seed": seed,
             "run_id": f"{head}-1x-s{seed}"}
            for head, settings in request["heads"].items() for seed in request["seeds"]]


def train_argv(spec, data_dir, runs_dir):
    return ["--data_dir", str(data_dir), "--models", MODEL, "--loss", spec["head"],
            "--encoder", spec["encoder"], "--encoder_revision", spec["encoder_revision"],
            "--pooling", spec["pooling"], "--dropout", str(spec["dropout"]),
            "--max_len", str(spec["max_len"]), "--batch_size", str(spec["batch_size"]),
            "--lr", str(spec["learning_rate"]), "--weight_decay", str(spec["weight_decay"]),
            "--warmup_frac", str(spec["warmup_frac"]), "--grad_clip", str(spec["grad_clip"]),
            "--precision", spec["precision"], "--cap", str(spec["cap"]),
            "--gaussian_sigma_floor", str(spec["sigma_floor"]), "--lognormal_sigma_floor", str(spec["sigma_floor"]),
            "--epochs", str(spec["epochs"]), "--patience", str(spec["patience"]),
            "--seed", str(spec["seed"]), "--select_best", "val_crps", "--save_model",
            "--validation_only", "--eval_every_epoch", "--no_progress",
            "--out_dir", str(runs_dir), "--run_name", spec["run_id"]]


def _write(path, obj):
    path.write_text(json.dumps(obj, indent=2))


def verify_inputs(request):
    import pandas as pd
    import pyarrow.parquet as pq
    from lenrank.gen.prepare_experiment import _sha256

    arms = ROOT / request["arms_name"]
    report = json.loads((arms / "cap_report.json").read_text())
    if report["cap"] != request["cap"]:
        raise ValueError("prepared cap differs from experiment cap")
    observed = {}
    for split in ("train", "val", "test"):
        path = arms / request["arm"] / f"{split}.parquet"
        actual = _sha256(path)
        if actual != report["output_sha256"][request["arm"]][split] or actual != request["expected_sha256"][split]:
            raise ValueError(f"{split} fingerprint differs from the verified v2 reference")
        count = pq.ParquetFile(path).metadata.num_rows
        if count != request["expected_rows"][split]:
            raise ValueError(f"{split} has {count} rows, expected {request['expected_rows'][split]}")
        frame = pd.read_parquet(path, columns=["prompt_hash", "model", "resp_len", "censored"])
        if set(frame["model"]) != {MODEL}:
            raise ValueError(f"{split} has unexpected answering models")
        from lenrank.gaussian import observations
        observations(frame["resp_len"], request["cap"], frame["censored"])
        observed[split] = {"sha256": actual, "rows": count, "prompts": set(frame["prompt_hash"])}
    for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
        if observed[a]["prompts"] & observed[b]["prompts"]:
            raise ValueError(f"prompt leakage between {a} and {b}")
    references = {}
    for spec in run_specs(request):
        ref = ROOT / "arm_runs" / f"{spec['reference']}-s{spec['seed']}"
        baseline = json.loads((ref / "spec.json").read_text())
        provenance = json.loads((ref / "provenance.json").read_text())
        for field in ("encoder", "encoder_revision", "pooling", "dropout", "max_len", "batch_size",
                      "learning_rate", "weight_decay", "warmup_frac", "grad_clip", "precision",
                      "cap", "arm", "seed", "epochs", "patience"):
            if baseline[field] != spec[field]:
                raise ValueError(f"reference {ref}: {field} differs from requested training settings")
        if provenance["arms_name"] != request["arms_name"] or provenance["arm_sha256"] != request["expected_sha256"]:
            raise ValueError(f"reference {ref}: dataset differs")
        references[spec["run_id"]] = {"spec": baseline, "provenance": provenance}
    return {"splits": {k: {"rows": v["rows"], "sha256": v["sha256"]} for k, v in observed.items()},
            "references": references}


@app.function(image=image, cpu=2, memory=8192, timeout=1800, volumes={"/data": volume})
def inspect_remote(request):
    volume.reload()
    return verify_inputs(request)


@app.function(image=image, gpu="A10G", memory=16384, timeout=24 * 60 * 60,
              volumes={"/data": volume}, max_containers=6)
def train_remote(spec, source, resume=False):
    from lenrank import eval_dist, train
    from lenrank.predict_gaussian import predict_split

    volume.reload()
    verified = verify_inputs(spec)
    runs = ROOT / "arm_runs" / _name(spec["study"])
    run = runs / _name(spec["run_id"])
    checkpoint = run / "training_checkpoint.pt"
    if resume:
        if json.loads((run / "spec.json").read_text()) != spec:
            raise ValueError("resume configuration differs")
        if json.loads((run / "provenance.json").read_text())["source"]["source_sha256"] != source["source_sha256"]:
            raise ValueError("resume source differs")
        if json.loads((run / "status.json").read_text())["state"] not in ("running", "failed"):
            raise ValueError("only interrupted/failed training can be resumed")
    else:
        run.mkdir(parents=True, exist_ok=False)
        _write(run / "spec.json", spec)
        _write(run / "provenance.json", {"source": {k: v for k, v in source.items() if k != "snapshot"},
                                        "arms_name": spec["arms_name"], "arm_sha256": spec["expected_sha256"],
                                        "verified": verified})
        (run / "source.zip").write_bytes(source["snapshot"])
    _write(run / "status.json", {"state": "running", "completed_epochs": 0})
    volume.commit()

    def persist(epoch):
        _write(run / "status.json", {"state": "running", "completed_epochs": epoch})
        volume.commit()
        return False

    try:
        result = train.main(train_argv(spec, ROOT / spec["arms_name"] / spec["arm"], runs),
                            checkpoint_path=checkpoint, resume=resume, on_epoch_complete=persist)
        _write(run / "status.json", {"state": "trained", "selection": result["meta"]["selection"]})
        volume.commit()
        predict_split(run, ROOT / spec["arms_name"] / spec["arm"], "test")
        for split in ("val", "test"):
            eval_dist.main(["--preds_dir", str(runs), "--runs", spec["run_id"], "--split", split,
                            "--cap", str(spec["cap"]), "--out_dir", str(run / f"eval_{split}")])
        _write(run / "status.json", {"state": "evaluated", "selection": result["meta"]["selection"]})
        volume.commit()
    except BaseException as exc:
        _write(run / "status.json", {"state": "failed", "error": f"{type(exc).__name__}: {exc}",
                                    "traceback": traceback.format_exc()[-4000:]})
        volume.commit()
        raise
    return {"run_id": spec["run_id"], "state": "evaluated", "run_dir": str(run)}


@app.function(image=image, cpu=4, memory=16384, timeout=24 * 60 * 60, volumes={"/data": volume})
def schedule_remote(request, policies, output, reuse):
    from lenrank.sched_study import main
    volume.reload()
    path = ROOT / "sched_studies" / _name(output)
    request_path = path.with_suffix(".request.json")
    if path.exists() or request_path.exists():
        raise FileExistsError(f"refusing to overwrite scheduling output {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    _write(request_path, request)
    argv = ["--request", str(request_path), "--root", str(ROOT / "arm_runs"), "--out_dir", str(path),
            "--policies", *policies]
    if reuse:
        argv += ["--reuse", *[str(ROOT / "sched_studies" / _name(name)) for name in reuse]]
    main(argv)
    volume.commit()
    return {"output": str(path)}


def source_info():
    import io
    import zipfile
    root = Path(__file__).resolve().parents[1]
    files = sorted((root / "lenrank").rglob("*.py")) + [Path(__file__).resolve()]
    buffer = io.BytesIO()
    h = hashlib.sha256()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as z:
        for path in files:
            name, content = str(path.relative_to(root)), path.read_bytes()
            h.update(name.encode())
            h.update(content)
            z.writestr(name, content)
    revision = subprocess.run(["git", "rev-parse", "HEAD"], cwd=root, capture_output=True, check=True, text=True).stdout.strip()
    return {"git_revision": revision, "source_sha256": h.hexdigest(), "snapshot": buffer.getvalue()}


def launch(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["inspect", "train", "schedule"])
    parser.add_argument("--request", default="experiments/cap_train.json")
    parser.add_argument("--study", help="new training output namespace, preserving previous attempts")
    parser.add_argument("--head", choices=["gaussian_censored", "lognormal_censored"])
    parser.add_argument("--seed", type=int, choices=[0, 1, 2])
    parser.add_argument("--resume", action="store_true", help="only after the previous training worker has stopped")
    parser.add_argument("--policies", nargs="+")
    parser.add_argument("--output", help="new scheduling output name")
    parser.add_argument("--reuse", nargs="*", default=[])
    parser.add_argument("--receipt", type=Path, help="save durable app/call IDs locally")
    args = parser.parse_args(argv)
    request = json.loads(Path(args.request).read_text()) if args.action == "schedule" else load_request(args.request)
    if args.study:
        if args.action == "schedule":
            parser.error("--study applies to training/inspection; use --output for scheduling")
        request["study"] = _name(args.study)
    if args.action == "schedule" and (not args.policies or not args.output):
        parser.error("schedule requires explicit --policies and --output")
    with app.run(detach=args.action != "inspect"):
        if args.action == "inspect":
            print(json.dumps(inspect_remote.remote(request), indent=2))
            return
        if args.action == "schedule":
            calls = {args.output: schedule_remote.spawn(request, args.policies, args.output, args.reuse)}
        else:
            inspect_remote.remote(request)
            source = source_info()
            specs = [s for s in run_specs(request) if (args.head is None or s["head"] == args.head)
                     and (args.seed is None or s["seed"] == args.seed)]
            calls = {s["run_id"]: train_remote.spawn(s, source, args.resume) for s in specs}
        receipt = {"app_url": app.get_dashboard_url(), "app_id": app.app_id,
                   "calls": {name: call.object_id for name, call in calls.items()}}
        if args.receipt:
            _write(args.receipt, receipt)
        print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    launch()
