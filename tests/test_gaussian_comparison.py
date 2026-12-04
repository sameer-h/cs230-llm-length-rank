"""Tests for Gaussian arm comparison and loss-history figures."""
import numpy as np
import pandas as pd
import pytest
import json
import platform
from importlib.metadata import version

from lenrank import compare_gaussian as C
from lenrank import gaussian


def frame():
    return pd.DataFrame({
        "conversation_id": ["a-0", "a-1", "b-0"], "prompt_hash": ["a", "a", "b"],
        "sample_idx": [0, 1, 0], "resp_len": [10, 20, 200],
        "censored": [False, False, True], "pred_mean": [-5.0, 50.0, 300.0],
        "pred_sigma": [10.0, 20.0, 30.0],
    })


def test_clipped_errors_and_constant_free_nll():
    df = frame()
    result = C.split_metrics(df, 100)
    errors = np.array([1 - 10, 50 - 20, 100 - 100])
    assert result["mae"] == pytest.approx(np.abs(errors).mean())
    assert result["rmse"] == pytest.approx(np.sqrt(np.mean(errors**2)))
    assert result["nll"] == pytest.approx(gaussian.nll(df.pred_mean, df.pred_sigma, df.resp_len))
    assert result["prompts"] == 2 and result["responses"] == 3
    row = C.make_row("arm_20x", {"train": result, "val": {**result, "mae": 25, "rmse": 30}, "test": result})
    assert row["mae_val_minus_train"] == pytest.approx(25 - result["mae"])
    assert row["rmse_val_minus_train"] == pytest.approx(30 - result["rmse"])


def test_exact_rows_and_checkpoint_reproduction():
    saved = frame()
    C.assert_same_rows(saved, saved.iloc[::-1])
    reproduced = saved.copy()
    reproduced.loc[0, "pred_mean"] += 0.05
    assert C.assert_reproduced(saved, reproduced)["pred_mean_max_abs_difference"] == pytest.approx(0.05)
    reproduced.loc[0, "pred_mean"] += 5
    with pytest.raises(ValueError, match="reproduce"):
        C.assert_reproduced(saved, reproduced)
    with pytest.raises(ValueError, match="rows differ"):
        C.assert_same_rows(saved, saved.iloc[:-1])
    wrong = saved.copy()
    wrong.loc[0, "resp_len"] += 1
    with pytest.raises(ValueError, match="rows differ"):
        C.assert_same_rows(saved, wrong)


def test_plot_history_one_and_multiple_epochs(tmp_path):
    one = pd.DataFrame({"step": [50, 100], "epoch": [0.5, 1.0], "loss": [5.0, 4.0]})
    multi = pd.DataFrame({"step": [50, 100, 150, 200], "epoch": [0.5, 1.0, 1.5, 2.0],
                          "loss": [5.0, 4.0, 3.8, 3.7]})
    C.plot_histories({"arm_1x": one, "arm_4x": multi}, tmp_path)
    for name in ("loss_arm_1x", "loss_arm_4x", "loss_comparison"):
        assert (tmp_path / f"{name}.png").stat().st_size > 0
        assert (tmp_path / f"{name}.pdf").stat().st_size > 0
    with pytest.raises(ValueError, match="ordered"):
        C.validate_history(multi.iloc[::-1])
    val = pd.DataFrame({"step": [100, 200], "val_nll": [5.1, 4.9]})
    C.plot_validation_histories({"arm_1x": val}, {"arm_1x": 100}, tmp_path)
    assert (tmp_path / "validation_loss_comparison.png").stat().st_size > 0
    with pytest.raises(ValueError, match="invalid validation history"):
        C.plot_validation_histories({"arm_1x": val.iloc[::-1]}, {"arm_1x": 100}, tmp_path)


def test_compare_three_runs_without_overwriting(tmp_path, monkeypatch):
    import torch
    import transformers

    arms = tmp_path / "arms"
    runs = tmp_path / "runs"
    versions = {"python": platform.python_version(), "torch": str(torch.__version__),
                "transformers": transformers.__version__,
                **{pkg: version(pkg) for pkg in ("numpy", "pandas", "pyarrow", "scipy", "scikit-learn")}}
    run_ids = {f"arm_{n}": f"run_{n}" for n in ("1x", "4x", "20x")}
    report = {"cap": 100, "output_sha256": {}}
    for arm, run_id in run_ids.items():
        (arms / arm).mkdir(parents=True)
        run = runs / run_id
        run.mkdir(parents=True)
        hashes = {}
        for split in ("train", "val", "test"):
            data = frame()[C.IDENTITY].copy()
            if split == "train":
                data["conversation_id"] = arm + data["conversation_id"]
            path = arms / arm / f"{split}.parquet"
            data.to_parquet(path, index=False)
            hashes[split] = C._sha256(path)
            if split != "train":
                pred = frame().copy()
                pred.to_parquet(run / f"{split}.parquet", index=False)
        report["output_sha256"][arm] = hashes
        (run / "config.json").write_text(json.dumps({"arm": arm, "cap": 100, "epochs": 1}))
        (run / "meta.json").write_text(json.dumps({"encoder_revision": "revision", "versions": versions}))
        (run / "provenance.json").write_text(json.dumps({"arm_sha256": hashes}))
        (run / "status.json").write_text(json.dumps({"state": "evaluated"}))
        (run / "model.pt").write_text("fixture")
        pd.DataFrame({"step": [1, 2], "epoch": [0.5, 1], "loss": [5, 4]}).to_csv(run / "train_log.csv", index=False)
    (arms / "cap_report.json").write_text(json.dumps(report))

    def fake_predict(run_dir, data_dir, split):
        data = pd.read_parquet(data_dir / f"{split}.parquet")
        data["pred_mean"] = frame()["pred_mean"]
        data["pred_sigma"] = frame()["pred_sigma"]
        path = run_dir / f"{split}.parquet"
        data.to_parquet(path, index=False)
        return path

    monkeypatch.setattr(C, "predict_split", fake_predict)
    out = tmp_path / "comparison"
    results = C.compare(runs, arms, run_ids, out)
    assert len(results) == 3 and (out / "metrics.md").is_file()
    assert (out / "comparison_meta.json").is_file()
    with pytest.raises(FileExistsError):
        C.compare(runs, arms, run_ids, out)
