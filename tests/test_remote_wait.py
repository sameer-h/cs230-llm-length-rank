"""Waiting for studies that another job is still running."""
import json

import pytest

from lenrank.remote_wait import wait_for_studies


def write(root, study, state):
    (root / study).mkdir(parents=True, exist_ok=True)
    (root / study / "status.json").write_text(json.dumps({"state": state}))


def test_returns_once_every_study_is_completed(tmp_path):
    write(tmp_path, "a", "running")
    refreshes = []

    def refresh():
        refreshes.append(1)
        if len(refreshes) == 2:
            write(tmp_path, "a", "completed_with_failures")
        if len(refreshes) == 3:
            write(tmp_path, "b", "completed")  # b had no status file at all until now

    assert wait_for_studies(tmp_path, ["a", "b"], hours=1, refresh=refresh, poll_s=0) == 3
    assert wait_for_studies(tmp_path, ["a", "b"], hours=1, refresh=refresh, poll_s=0) == 0


def test_a_failed_study_or_a_timeout_stops_the_wait(tmp_path):
    write(tmp_path, "a", "completed")
    write(tmp_path, "b", "failed")
    with pytest.raises(RuntimeError, match="b failed"):
        wait_for_studies(tmp_path, ["a", "b"], hours=1, refresh=lambda: None, poll_s=0)
    write(tmp_path, "b", "running")
    with pytest.raises(TimeoutError, match="b"):
        wait_for_studies(tmp_path, ["a", "b"], hours=1e-9, refresh=lambda: None, poll_s=0)
