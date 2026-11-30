"""Compare saved Gaussian runs on their own training and shared evaluation splits."""
from __future__ import annotations

import json
import platform
import tempfile
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd

from lenrank import gaussian
from lenrank.gen.prepare_experiment import _sha256
from lenrank.predict_gaussian import predict_split

IDENTITY = ["conversation_id", "prompt_hash", "sample_idx", "resp_len", "censored"]


def align_identity(frame: pd.DataFrame) -> pd.DataFrame:
    missing = set(IDENTITY) - set(frame.columns)
    if missing:
        raise ValueError(f"missing identity columns: {sorted(missing)}")
    if frame["conversation_id"].isna().any() or frame["conversation_id"].duplicated().any():
        raise ValueError("conversation IDs must be unique and non-null")
    return frame.sort_values("conversation_id", kind="stable").reset_index(drop=True)


def assert_same_rows(left: pd.DataFrame, right: pd.DataFrame) -> None:
    a, b = align_identity(left), align_identity(right)
    try:
        pd.testing.assert_frame_equal(a[IDENTITY], b[IDENTITY], check_dtype=False)
    except AssertionError as exc:
        raise ValueError("prediction and dataset rows differ") from exc


def assert_reproduced(saved: pd.DataFrame, reproduced: pd.DataFrame,
                      rtol: float = 1e-3, atol: float = 0.1) -> dict:
    assert_same_rows(saved, reproduced)
    a, b = align_identity(saved), align_identity(reproduced)
    result = {}
    for column in ("pred_mean", "pred_sigma"):
        x, y = a[column].to_numpy(float), b[column].to_numpy(float)
        if not np.isfinite(x).all() or not np.isfinite(y).all() or not np.allclose(x, y, rtol=rtol, atol=atol):
            raise ValueError(f"reloaded checkpoint does not reproduce saved validation {column}")
        result[f"{column}_max_abs_difference"] = float(np.max(np.abs(x - y)))
    return {"rtol": rtol, "atol_tokens": atol, **result}


def split_metrics(pred: pd.DataFrame, cap: float) -> dict:
    if pred.empty or cap <= 1:
        raise ValueError("metrics require a nonempty split and cap greater than one")
    y = pred["resp_len"].to_numpy(dtype=np.float64)
    mu = pred["pred_mean"].to_numpy(dtype=np.float64)
    sigma = pred["pred_sigma"].to_numpy(dtype=np.float64)
    nll = gaussian.nll(mu, sigma, y)
    residual = np.clip(mu, 1, cap) - np.clip(y, 1, cap)
    return {"nll": nll, "mae": float(np.mean(np.abs(residual))),
            "rmse": float(np.sqrt(np.mean(residual * residual))),
            "responses": len(pred), "prompts": int(pred["prompt_hash"].nunique())}


def make_row(arm: str, splits: dict[str, dict]) -> dict:
    row = {"arm": arm, "train_prompts": splits["train"]["prompts"],
           "train_responses": splits["train"]["responses"]}
    for split in ("train", "val", "test"):
        for metric in ("nll", "mae", "rmse"):
            row[f"{split}_{metric}"] = splits[split][metric]
    for metric in ("mae", "rmse"):
        row[f"{metric}_val_minus_train"] = splits["val"][metric] - splits["train"][metric]
    return row


def markdown_table(frame: pd.DataFrame) -> str:
    headers = list(frame.columns)
    lines = ["| " + " | ".join(headers) + " |", "| " + " | ".join(["---"] * len(headers)) + " |"]
    for row in frame.itertuples(index=False, name=None):
        lines.append("| " + " | ".join(f"{v:.3f}" if isinstance(v, (float, np.floating)) else str(v) for v in row) + " |")
    return "\n".join(lines) + "\n"


def validate_history(history: pd.DataFrame) -> None:
    if history.empty or not {"step", "epoch", "loss"}.issubset(history.columns):
        raise ValueError("training history is empty or missing columns")
    if not np.isfinite(history[["step", "epoch", "loss"]].to_numpy(float)).all():
        raise ValueError("training history contains nonfinite values")
    if (history["step"].diff().dropna() <= 0).any() or (history["epoch"].diff().dropna() < 0).any():
        raise ValueError("training history is not ordered")


def plot_histories(histories: dict[str, pd.DataFrame], out_dir: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    def draw(arm_logs, name):
        fig, ax = plt.subplots(figsize=(7, 4))
        for arm, log in arm_logs.items():
            validate_history(log)
            ax.plot(log["epoch"], log["loss"], marker=".", linewidth=1.2, label=arm)
        ax.set_xlabel("Epoch (fractional)")
        ax.set_ylabel("Training NLL (constant omitted)")
        ax.set_title("Training loss (mean per logging window)")
        ax.grid(alpha=0.25)
        ax.legend()
        fig.tight_layout()
        for suffix in ("png", "pdf"):
            fig.savefig(out_dir / f"{name}.{suffix}", dpi=160)
        plt.close(fig)

    for arm, history in histories.items():
        draw({arm: history}, f"loss_{arm}")
    draw(histories, "loss_comparison")


def plot_validation_histories(histories: dict[str, pd.DataFrame], steps_per_epoch: dict[str, int],
                              out_dir: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7, 4))
    for arm, history in histories.items():
        if (history.empty or not {"step", "val_nll"}.issubset(history.columns)
                or not np.isfinite(history[["step", "val_nll"]].to_numpy(float)).all()
                or (history["step"].diff().dropna() <= 0).any() or steps_per_epoch[arm] <= 0):
            raise ValueError(f"{arm}: invalid validation history")
        ax.plot(history["step"] / steps_per_epoch[arm], history["val_nll"], marker=".", label=arm)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Validation NLL (constant omitted)")
    ax.set_title("Validation loss")
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()
    for suffix in ("png", "pdf"):
        fig.savefig(out_dir / f"validation_loss_comparison.{suffix}", dpi=160)
    plt.close(fig)


def compare(runs_root: Path, arms_dir: Path, run_ids: dict[str, str], out_dir: Path,
            baseline: str = "arm_20x") -> pd.DataFrame:
    if out_dir.exists():
        raise FileExistsError(f"refusing to overwrite {out_dir}")
    if set(run_ids) != {"arm_1x", "arm_4x", "arm_20x"}:
        raise ValueError("exactly one run per 1x, 4x and 20x arm is required")
    report = json.loads((arms_dir / "cap_report.json").read_text())
    cap = float(report["cap"])
    configs, metadata, provenance, datasets, predictions, histories, val_histories = {}, {}, {}, {}, {}, {}, {}
    for arm, run_id in run_ids.items():
        run = runs_root / run_id
        if json.loads((run / "status.json").read_text())["state"] != "evaluated":
            raise ValueError(f"{run_id} has not completed held-out evaluation")
        configs[arm] = json.loads((run / "config.json").read_text())
        metadata[arm] = json.loads((run / "meta.json").read_text())
        provenance[arm] = json.loads((run / "provenance.json").read_text())
        histories[arm] = pd.read_csv(run / "train_log.csv")
        if metadata[arm].get("args", {}).get("eval_every_epoch"):
            val_histories[arm] = pd.read_csv(run / "val_history.csv")
            steps_per_epoch = metadata[arm]["steps_per_epoch"]
            expected = set(range(steps_per_epoch, metadata[arm]["steps"] + 1, steps_per_epoch))
            if not expected.issubset(set(val_histories[arm]["step"])):
                raise ValueError(f"{run_id} is missing epoch-end validation")
        if configs[arm]["arm"] != arm or configs[arm]["cap"] != cap:
            raise ValueError(f"{run_id} has a different arm or cap")
        for split in ("train", "val", "test"):
            path = arms_dir / arm / f"{split}.parquet"
            digest = _sha256(path)
            if digest != report["output_sha256"][arm][split] or digest != provenance[arm]["arm_sha256"][split]:
                raise ValueError(f"{arm}/{split} fingerprint changed")
            datasets[arm, split] = pd.read_parquet(path)
        for split in ("val", "test"):
            predictions[arm, split] = pd.read_parquet(run / f"{split}.parquet")
            assert_same_rows(predictions[arm, split], datasets[arm, split])

    reference = configs[baseline]
    expected_revision = metadata[baseline]["encoder_revision"]
    if not expected_revision:
        raise ValueError("baseline encoder revision is unavailable")
    for arm in run_ids:
        for key in reference.keys() - {"arm"}:
            if configs[arm].get(key) != reference[key]:
                raise ValueError(f"{arm}: {key} differs from baseline")
        if metadata[arm]["encoder_revision"] != expected_revision:
            raise ValueError(f"{arm}: encoder revision differs from baseline")
        for split in ("val", "test"):
            assert_same_rows(datasets[baseline, split], datasets[arm, split])
            assert_same_rows(predictions[baseline, split], predictions[arm, split])
    import torch
    import transformers
    current_versions = {"python": platform.python_version(), "torch": str(torch.__version__),
                        "transformers": transformers.__version__,
                        **{pkg: version(pkg) for pkg in ("numpy", "pandas", "pyarrow", "scipy", "scikit-learn")}}
    if current_versions != metadata[baseline]["versions"]:
        raise ValueError(f"baseline dependency versions differ: saved={metadata[baseline]['versions']}, current={current_versions}")

    reproduction = {}
    for arm, run_id in run_ids.items():
        with tempfile.TemporaryDirectory(prefix="lenrank-eval-") as tmp:
            temp_run = Path(tmp)
            (temp_run / "model.pt").symlink_to((runs_root / run_id / "model.pt").resolve())
            if arm == baseline:
                val_path = predict_split(temp_run, arms_dir / arm, "val")
                reproduction[arm] = assert_reproduced(predictions[arm, "val"], pd.read_parquet(val_path))
            train_path = predict_split(temp_run, arms_dir / arm, "train")
            predictions[arm, "train"] = pd.read_parquet(train_path)
            assert_same_rows(predictions[arm, "train"], datasets[arm, "train"])

    rows = []
    for arm in run_ids:
        metrics = {s: split_metrics(predictions[arm, s], cap) for s in ("train", "val", "test")}
        row = make_row(arm, metrics)
        if "steps_per_epoch" in metadata[arm]:
            row["completed_epochs"] = metadata[arm]["steps"] / metadata[arm]["steps_per_epoch"]
            row["stopped_early"] = metadata[arm].get("stopped_early", False)
        rows.append(row)
    result = pd.DataFrame(rows)
    out_dir.mkdir(parents=True, exist_ok=False)
    result.to_csv(out_dir / "metrics.csv", index=False)
    (out_dir / "metrics.md").write_text(markdown_table(result))
    plot_histories(histories, out_dir)
    if val_histories:
        plot_validation_histories(val_histories, {arm: metadata[arm]["steps_per_epoch"] for arm in val_histories},
                                  out_dir)
    details = {"runs": run_ids, "cap": cap, "encoder_revision": expected_revision,
               "nll": "uncensored Gaussian density without normalizing constant",
               "errors": "mean and observed length clipped to [1, cap]",
               "gap": "validation minus training", "source_provenance": provenance,
               "checkpoint_reproduction": reproduction,
               "split_counts": {arm: {s: {"responses": len(datasets[arm, s]),
                                           "prompts": int(datasets[arm, s]["prompt_hash"].nunique())}
                                      for s in ("train", "val", "test")} for arm in run_ids}}
    (out_dir / "comparison_meta.json").write_text(json.dumps(details, indent=2))
    return result
