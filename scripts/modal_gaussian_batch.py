"""Launch all three Gaussian arms and their evaluation as one detached Modal batch."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from scripts.modal_gaussian_train import app, batch_remote, source_info, validate_config


def build_configs(epochs: int) -> dict:
    if epochs <= 0:
        raise ValueError("epochs must be positive")
    root = Path(__file__).resolve().parents[1]
    configs = {arm: json.loads((root / "experiments" / f"gaussian_{arm[4:]}.json").read_text())
               for arm in ("arm_1x", "arm_4x", "arm_20x")}
    revision = configs["arm_1x"]["encoder_revision"]
    for config in configs.values():
        config["epochs"] = epochs
        config["encoder_revision"] = revision
        validate_config(config)
    return configs


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch-id", required=True)
    parser.add_argument("--epochs", type=int, required=True)
    parser.add_argument("--arms-name", default="qwen_arms_v1")
    args = parser.parse_args(argv)
    configs = build_configs(args.epochs)
    with app.run(detach=True):
        call = batch_remote.spawn(configs, args.batch_id, args.arms_name, source_info())
        print(f"App: {app.get_dashboard_url()}\nFunction call: {call.object_id}\n"
              f"Logs: modal app logs {app.app_id} -f", flush=True)


if __name__ == "__main__":
    main()
