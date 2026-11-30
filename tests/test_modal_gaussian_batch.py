"""Tests for the detached Gaussian batch coordinator."""
import json

import pytest

pytest.importorskip("modal")

from scripts import modal_gaussian_batch as launcher
from scripts import modal_gaussian_train as runner


def test_configs_are_comparable_and_preserve_originals():
    configs = launcher.build_configs(50)
    assert {config["epochs"] for config in configs.values()} == {50}
    assert len({tuple(sorted((k, str(v)) for k, v in config.items() if k != "arm"))
                for config in configs.values()}) == 1
    with pytest.raises(ValueError, match="positive"):
        launcher.build_configs(0)


def test_batch_runs_evaluation_before_comparison(tmp_path, monkeypatch):
    configs = launcher.build_configs(50)
    events = []

    class Volume:
        def reload(self):
            pass

        def commit(self):
            pass

    class Call:
        def __init__(self, name):
            self.name = name
            self.object_id = name

        def get(self):
            events.append(("get", self.name))
            return ({"output": "/data/gaussian_comparisons/example"} if self.name == "comparison"
                    else {"state": "evaluated"})

    def spawn_arm(config, run_id, arms_name, source):
        events.append(("spawn", config["arm"]))
        return Call(config["arm"])

    def spawn_compare(run_ids, output, arms_name):
        assert {event for event in events if event[0] == "get"} == {
            ("get", arm) for arm in configs
        }
        events.append(("compare", output))
        return Call("comparison")

    monkeypatch.setattr(runner, "ROOT", tmp_path)
    monkeypatch.setattr(runner, "volume", Volume())
    monkeypatch.setattr(runner.train_and_test_remote, "spawn", spawn_arm)
    monkeypatch.setattr(runner.compare_batch_remote, "spawn", spawn_compare)
    status = runner.batch_remote.local(configs, "example", "arms", {"source_sha256": "abc"})
    assert status["state"] == "completed"
    assert json.loads((tmp_path / "gaussian_batches/example/status.json").read_text()) == status
    assert events[-2:] == [("compare", "example"), ("get", "comparison")]


def test_worker_trains_then_tests(monkeypatch):
    events = []
    def train(*args):
        events.append(("train", args))
        return {"state": "trained"}
    monkeypatch.setattr(runner.train_remote, "local", train)
    monkeypatch.setattr(runner.test_remote, "local", lambda *args: events.append(("test", args)))
    runner.train_and_test_remote.local({"arm": "arm_1x"}, "run", "arms", {"hash": "abc"})
    assert [event[0] for event in events] == ["train", "test"]


def test_batch_waits_for_other_arms_after_failure(tmp_path, monkeypatch):
    class Volume:
        def reload(self):
            pass

        def commit(self):
            pass

    calls = []

    class Call:
        def __init__(self, arm):
            self.arm = self.object_id = arm

        def get(self):
            calls.append(self.arm)
            if self.arm == "arm_1x":
                raise RuntimeError("failed")
            return {"state": "evaluated"}

    monkeypatch.setattr(runner, "ROOT", tmp_path)
    monkeypatch.setattr(runner, "volume", Volume())
    monkeypatch.setattr(runner.train_and_test_remote, "spawn",
                        lambda config, *args: Call(config["arm"]))
    with pytest.raises(RuntimeError, match="arm_1x"):
        runner.batch_remote.local(launcher.build_configs(20), "failed-batch", "arms", {})
    assert calls == ["arm_1x", "arm_4x", "arm_20x"]
    status = json.loads((tmp_path / "gaussian_batches/failed-batch/status.json").read_text())
    assert status["state"] == "failed" and "arm_1x" in status["failures"]


def test_worker_does_not_test_interrupted_training(monkeypatch):
    monkeypatch.setattr(runner.train_remote, "local", lambda *args: {"state": "interrupted"})
    def unexpected_test(*args):
        pytest.fail("interrupted training must not run test evaluation")
    monkeypatch.setattr(runner.test_remote, "local", unexpected_test)
    assert runner.train_and_test_remote.local({}, "run", "arms", {})["state"] == "interrupted"


def test_stop_request_requires_running_run(tmp_path, monkeypatch):
    class Volume:
        def reload(self):
            pass

        def commit(self):
            pass

    run = tmp_path / "gaussian_runs" / "example"
    run.mkdir(parents=True)
    (run / "status.json").write_text(json.dumps({"state": "running"}))
    monkeypatch.setattr(runner, "ROOT", tmp_path)
    monkeypatch.setattr(runner, "volume", Volume())
    assert runner.request_stop_remote.local("example")["state"] == "stop_requested"
    assert (tmp_path / "gaussian_stop_requests" / "example.json").is_file()
    (run / "status.json").write_text(json.dumps({"state": "evaluated"}))
    with pytest.raises(ValueError, match="not running"):
        runner.request_stop_remote.local("example")
