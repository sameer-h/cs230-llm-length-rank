"""Wait for studies that another job is still running.

Each study keeps a status.json with a "state". A job that depends on other studies (the
scheduling experiment needs trained predictors, a joint analysis needs every study it
includes) polls those files and starts once all of them are completed.
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Callable, Iterable


def _state(root: Path, study: str) -> str:
    try:
        return str(json.loads((root / study / "status.json").read_text()).get("state", ""))
    except (OSError, ValueError):  # not started yet, or caught while being written
        return ""


def wait_for_studies(root: str | Path, studies: Iterable[str], hours: float, refresh: Callable[[], None],
                     poll_s: float = 60.0) -> int:
    """Block until every study under `root` is completed; returns how many times it polled.

    `refresh` brings the local view of `root` up to date (a Volume reload). A study in state
    "failed" raises RuntimeError; running out of `hours` raises TimeoutError.
    """
    root, studies = Path(root), list(studies)
    deadline, polls = time.monotonic() + 3600.0 * hours, 0
    while True:
        states = {s: _state(root, s) for s in studies}
        failed = [s for s, state in states.items() if state == "failed"]
        if failed:
            raise RuntimeError(f"{', '.join(failed)} failed")
        waiting = [s for s, state in states.items() if not state.startswith("completed")]
        if not waiting:
            return polls
        if time.monotonic() >= deadline:
            raise TimeoutError(f"still waiting for {', '.join(waiting)} after {hours} hours")
        time.sleep(poll_s)
        refresh()
        polls += 1
