"""Wait for studies that another job is still running."""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Callable, Iterable


def _state(root: Path, study: str) -> str:
    try:
        return str(json.loads((root / study / "status.json").read_text()).get("state", ""))
    except (OSError, ValueError):
        return ""


def wait_for_studies(root: str | Path, studies: Iterable[str], hours: float, refresh: Callable[[], None],
                     poll_s: float = 60.0) -> int:
    """Wait until every listed study is completed."""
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
