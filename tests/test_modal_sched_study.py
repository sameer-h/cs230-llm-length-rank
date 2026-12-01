"""The Modal wrapper of the scheduling experiment, run locally against a temporary directory."""
import json

import numpy as np
import pandas as pd
import pytest

from test_sched_study import write_runs

pytest.importorskip("modal")

from scripts import modal_sched_study as launcher  # noqa: E402


class Volume:
    def reload(self):
        pass

    def commit(self):
        pass


@pytest.fixture()
def setup(tmp_path, monkeypatch):
    runs = write_runs(tmp_path / "arm_runs" / "unit", n_prompts=20)
    request = {"study": "sched-unit", "runs": {k: f"unit/{v}" for k, v in runs.items()}, "ours": "dist_1x",
               "seeds": [0, 1], "sim_seeds": 1, "loads": [0.7], "slots": [1, 2], "prefill_cost": [0.02],
               "slack": [2], "tie_tau": [1200], "ltr": [[4000, 500]]}
    monkeypatch.setattr(launcher, "ROOT", tmp_path)
    monkeypatch.setattr(launcher, "volume", Volume())
    monkeypatch.setattr(launcher, "_PREDICTORS", {})
    calls = []

    def fake_map(cells, kwargs, **_):
        for cell in cells:
            calls.append(cell)
            yield launcher.cell_remote.local(cell, **kwargs)

    monkeypatch.setattr(launcher.cell_remote, "map", fake_map)
    return tmp_path, request, calls


def test_request_file_is_checked_before_launch(tmp_path):
    path = tmp_path / "request.json"
    path.write_text(json.dumps({"study": "a/b"}))
    with pytest.raises(ValueError, match="single path component"):
        launcher.load_request(path)
    path.write_text(json.dumps({"study": "ok", "loads": [0.5]}))
    assert launcher.load_request(path)["study"] == "ok"


def test_study_runs_every_cell_and_writes_the_analysis(setup):
    root, request, calls = setup
    status = launcher.study_remote.local(request, {"source_sha256": "abc"})
    study = root / "sched_studies" / "sched-unit"
    assert status["state"] == "completed" and status["cells"] == 4 and status["done"] == 4 and len(calls) == 4
    assert len(list((study / "cells").glob("*.json"))) == 4
    rows = pd.read_csv(study / "analysis" / "rows.csv")
    assert set(rows["train_seed"]) == {0, 1} and {"gittins", "fair_S2", "l1", "tie_tau1200"} <= set(rows["policy"])
    assert (study / "analysis" / "summary.md").is_file() and (study / "analysis" / "paired.csv").is_file()
    inputs = np.load(study / "inputs_s0.npz")
    assert inputs["dist_1x__probs"].shape == (20, 64) and inputs["resp_len"].shape == (400,)
    assert inputs["l1_1x__length"].shape == inputs["prompt"].shape == (400,)
    assert json.loads((study / "status.json").read_text())["state"] == "completed"


def test_relaunch_reuses_finished_cells_and_rejects_a_changed_request(setup):
    root, request, calls = setup
    launcher.study_remote.local(request, {"source_sha256": "abc"})
    cell_file = sorted((root / "sched_studies" / "sched-unit" / "cells").glob("*.json"))[0]
    cell_file.unlink()
    calls.clear()
    status = launcher.study_remote.local(request, {"source_sha256": "abc"})
    assert len(calls) == 1 and status["done"] == 4 and status["state"] == "completed"
    with pytest.raises(ValueError, match="different request"):
        launcher.study_remote.local({**request, "slack": [3]}, {"source_sha256": "abc"})


def test_failed_cells_are_reported(setup, monkeypatch):
    root, request, _ = setup

    def broken_map(cells, kwargs, **_):
        for k, cell in enumerate(cells):
            yield RuntimeError("boom") if k == 0 else launcher.cell_remote.local(cell, **kwargs)

    monkeypatch.setattr(launcher.cell_remote, "map", broken_map)
    status = launcher.study_remote.local(request, {"source_sha256": "abc"})
    assert status["state"] == "completed_with_failures" and status["done"] == 3 and len(status["failures"]) == 1


def test_study_can_wait_for_predictors_that_are_still_training(setup, monkeypatch):
    root, request, calls = setup
    status_file = root / "arm_studies" / "unit" / "status.json"
    status_file.parent.mkdir(parents=True)
    status_file.write_text(json.dumps({"state": "running"}))
    seen = []

    class LateVolume(Volume):
        def reload(self):
            seen.append(len(calls))
            if len(seen) == 3:
                status_file.write_text(json.dumps({"state": "completed"}))

    monkeypatch.setattr(launcher, "volume", LateVolume())
    monkeypatch.setattr(launcher, "WAIT_POLL_S", 0.0)
    status = launcher.study_remote.local(request, {"source_sha256": "abc"}, {"studies": ["unit"], "hours": 1})
    assert status["state"] == "completed" and seen[:3] == [0, 0, 0] and len(calls) == 4

    path = root / "request.json"
    path.write_text(json.dumps({**request, "wait_for": {"studies": ["unit"], "hours": 2}}))
    plain, wait = launcher.split_wait(launcher.load_request(path))
    assert plain == request and wait == {"studies": ["unit"], "hours": 2}
    assert launcher.split_wait(dict(request)) == (request, None)
    path.write_text(json.dumps({**request, "wait_for": {"studies": ["a/b"], "hours": 2}}))
    with pytest.raises(ValueError):
        launcher.load_request(path)
