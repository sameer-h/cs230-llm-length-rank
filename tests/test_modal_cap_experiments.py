import json
from pathlib import Path

import pytest

pytest.importorskip("modal")
from scripts import modal_cap_experiments as runner
from lenrank.gen.prepare_experiment import _sha256
from lenrank.testing_utils import make_fake_processed


def test_six_runs_match_each_baselines_epoch_budget():
    request = runner.load_request(Path(__file__).parents[1] / "experiments" / "cap_train.json")
    specs = runner.run_specs(request)
    assert len(specs) == 6 and len({s["run_id"] for s in specs}) == 6
    for spec in specs:
        assert spec["epochs"] == (6 if spec["head"] == "gaussian_censored" else 10)
        assert spec["patience"] == (3 if spec["head"] == "gaussian_censored" else 10)
        argv = runner.train_argv(spec, "arms", "runs")
        assert "--validation_only" in argv and "--save_model" in argv
        assert argv[argv.index("--select_best") + 1] == "val_crps"


def test_preflight_fingerprints_and_baseline_settings(tmp_path, monkeypatch):
    monkeypatch.setattr(runner, "ROOT", tmp_path)
    request = runner.load_request(Path(__file__).parents[1] / "experiments" / "cap_train.json")
    request["expected_sha256"], request["expected_rows"] = {}, {}
    data = tmp_path / request["arms_name"] / request["arm"]
    data.mkdir(parents=True)
    for i, split in enumerate(("train", "val", "test")):
        frame = make_fake_processed(10, models_=(runner.MODEL,), seed=i)
        frame["prompt_hash"] = split + frame["prompt_hash"]
        frame["censored"] = False
        path = data / f"{split}.parquet"
        frame.to_parquet(path, index=False)
        request["expected_sha256"][split] = _sha256(path)
        request["expected_rows"][split] = 10
    report = {"cap": 2048, "output_sha256": {request["arm"]: request["expected_sha256"]}}
    (data.parent / "cap_report.json").write_text(json.dumps(report))
    for spec in runner.run_specs(request):
        ref = tmp_path / "arm_runs" / f"{spec['reference']}-s{spec['seed']}"
        ref.mkdir(parents=True)
        (ref / "spec.json").write_text(json.dumps(spec))
        (ref / "provenance.json").write_text(json.dumps({
            "arms_name": request["arms_name"], "arm_sha256": request["expected_sha256"]}))
    verified = runner.verify_inputs(request)
    assert verified["splits"]["train"]["rows"] == 10
    spec_path = tmp_path / "arm_runs" / f"{request['heads']['gaussian_censored']['reference']}-s0" / "spec.json"
    baseline = json.loads(spec_path.read_text())
    baseline["epochs"] = 1
    spec_path.write_text(json.dumps(baseline))
    with pytest.raises(ValueError, match="epochs"):
        runner.verify_inputs(request)
