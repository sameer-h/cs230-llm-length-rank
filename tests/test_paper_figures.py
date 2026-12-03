"""Tests for the report figures."""
import numpy as np
import pandas as pd
import pytest

from scripts.figures import paper_figures as pf


def arm_dir(path, shift):
    path.mkdir()
    rows = [{"head": head, "arm": arm, "seed": seed, "crps": 80 + shift + 5 * k + seed, "coverage_90": 0.88 - 0.04 * k}
            for head in ("dist", "l1") for k, arm in enumerate(("1x", "4x", "20x")) for seed in range(3)]
    pd.DataFrame(rows).to_csv(path / "per_run.csv", index=False)
    return path


def sched_file(path, policies):
    rows = []
    for slots in (1, 8):
        for rho in (0.5, 0.9):
            for k, policy in enumerate(policies):
                slow = np.linspace(1.2 + k, 2.0 + k, 10)
                rows.append({"rho": rho, "n_slots": slots, "prefill_cost": 0.015, "policy": policy,
                             "mean_latency": 500.0 + 10 * k, "worst_decile_slowdown": slow.max(),
                             **{f"slow_d{d}": v for d, v in enumerate(slow)}})
    pd.DataFrame(rows).to_csv(path, index=False)
    return path


@pytest.fixture()
def drawn(tmp_path, monkeypatch):
    legends = {}

    def keep(fig, out, name):
        legends[name] = [t.get_text() for t in fig.legends[0].get_texts()]

    monkeypatch.setattr(pf, "_save", keep)
    main = sched_file(tmp_path / "a.csv", ["l1", "gittins", "l1_preempt", "tie", "ltr"])
    more = sched_file(tmp_path / "b.csv", ["l1", "gittins", "gittins_lognormal_1x"])
    pf.main(["--arms", str(arm_dir(tmp_path / "large", 0)), "--arms_small", str(arm_dir(tmp_path / "small", 8)),
             "--sched", str(main), str(more), "--also", "gittins_lognormal_1x", "--out", str(tmp_path / "figures")])
    return legends


def test_budget_figure_shows_both_budgets(drawn):
    assert drawn["budget"][-2:] == ["40,000 generations", "160,000 generations"]


def test_extra_predictor_is_drawn_from_the_second_study(drawn):
    assert drawn["latency"] == ["Gittins, 64-bin (ours)", "preemptive L1", "TIE", "LTR", "Gittins, log-normal head"]
    assert "Gittins, log-normal head" in drawn["fairness"]


def test_figures_are_saved(tmp_path):
    main = sched_file(tmp_path / "a.csv", ["l1", "gittins"])
    pf.main(["--arms", str(arm_dir(tmp_path / "large", 0)), "--sched", str(main), "--out", str(tmp_path / "figures")])
    assert sorted(p.name for p in (tmp_path / "figures").glob("*.pdf")) == ["budget.pdf", "fairness.pdf", "latency.pdf"]
