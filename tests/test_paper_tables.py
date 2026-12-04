"""Tests for the report tables."""
import pandas as pd
import pytest

from scripts.figures import paper_tables as pt


def arm_dir(path, rows):
    path.mkdir(parents=True)
    frame = pd.DataFrame(rows, columns=["head", "arm", "crps_mean", "crps_sd", "pinball_95_mean", "coverage_90_mean",
                                        "below_q95_mean", "kendall_tau_b_mean"])
    frame.to_csv(path / "summary.csv", index=False)
    return path


def sched_dir(path, rows):
    path.mkdir(parents=True)
    frame = pd.DataFrame(rows, columns=["rho", "n_slots", "prefill_cost", "policy", "mean_latency",
                                        "worst_decile_slowdown", "change", "change_lo", "change_hi"])
    frame.drop(columns=["change", "change_lo", "change_hi"]).to_csv(path / "summary.csv", index=False)
    frame[frame["policy"] != "l1"].drop(columns=["mean_latency", "worst_decile_slowdown"]).to_csv(
        path / "paired.csv", index=False)
    return path


@pytest.fixture()
def arms(tmp_path):
    small = arm_dir(tmp_path / "small", [("dist", "1x", 88.9, 0.7, 24.5, 0.885, 0.942, 0.680),
                                         ("l1", "1x", 122.7, 1.3, 66.0, None, None, 0.690)])
    large = arm_dir(tmp_path / "large", [("dist", "1x", 81.7, 1.0, 20.8, 0.878, 0.941, 0.722),
                                         ("l1", "1x", 112.9, 0.5, 66.7, None, None, 0.726)])
    extra = arm_dir(tmp_path / "extra", [("lognormal", "1x", 84.3, 0.7, 23.4, 0.832, 0.923, 0.715),
                                         ("lognormal_censored", "1x", 83.0, 0.4, 22.0, 0.861, 0.930, 0.717)])
    return small, large, extra


def test_budget_table_has_a_row_for_every_head_found(arms):
    small, large, extra = arms
    table = pt.budget_table(pt.load_arms([small]), pt.load_arms([large, extra]))
    rows = [line.strip() for line in table.splitlines() if "$\\times$1" in line]
    assert [r.split(" & ")[0] for r in rows] == ["64-bin (ours)", "Log-normal", "lognormal censored", "L1"]
    assert "\\textbf{88.9} $\\pm$ 0.7" in rows[0] and "\\textbf{81.7} $\\pm$ 1.0" in rows[0]
    assert "87.8 & 94.1 & 0.722" in rows[0]
    assert "40{,}000 & -- & 160{,}000 & 84.3 $\\pm$ 0.7" in rows[1]
    assert "-- & -- & 0.726" in rows[3]


@pytest.fixture()
def sched(tmp_path):
    main = sched_dir(tmp_path / "main", [
        (0.5, 1, 0.015, "l1", 600.0, 17.5, None, None, None),
        (0.5, 1, 0.015, "gittins", 489.0, 1.81, -0.185, -0.186, -0.183),
        (0.5, 1, 0.015, "gittins_loadcharge", 489.0, 2.10, -0.185, -0.186, -0.183),
        (0.5, 1, 0.015, "gittins_gaussian_1x", 492.0, 2.24, -0.001, -0.004, 0.002),
        (0.5, 8, 0.015, "l1", 323.0, 1.25, None, None, None),
        (0.5, 8, 0.015, "gittins", 322.0, 1.02, -0.003, -0.004, -0.002)])
    more = sched_dir(tmp_path / "more", [
        (0.5, 1, 0.015, "l1", 600.0, 17.5, None, None, None),
        (0.5, 1, 0.015, "gittins", 1.0, 1.0, 0.5, 0.4, 0.6),
        (0.5, 1, 0.015, "gittins_lognormal_censored_1x", 490.0, 1.92, -0.180, -0.181, -0.178)])
    return main, more


def test_sched_rows_come_from_every_study_and_the_first_one_wins(sched):
    df = pt.load_sched(sched)
    assert len(df) == 7
    ours = df[(df["policy"] == "gittins") & (df["n_slots"] == 1)].iloc[0]
    assert ours["mean_latency"] == 489.0 and ours["change"] == pytest.approx(-18.5)


def test_predictor_rows_skip_the_charge_variants(sched):
    rows = pt.predictor_rows(pt.load_sched(sched))
    assert rows == [("gittins_gaussian_1x", "\\quad Gaussian head"),
                    ("gittins_lognormal_censored_1x", "\\quad lognormal censored 1x")]


def test_sched_table_marks_fair_cells_and_unclear_changes(sched):
    df = pt.load_sched(sched)
    table = pt.sched_table(df, 1, 0.015, [("gittins", "Ours"), *pt.predictor_rows(df)], "caption", "tab:x", loads=[0.5])
    lines = {line.strip().split(" & ")[0]: line.strip() for line in table.splitlines() if " & " in line}
    assert lines["Fairness line $1/(1-\\rho)$"].endswith("& 2.00 \\\\")
    assert lines["Ours"] == "Ours & $-$18.5 & \\textbf{1.81} \\\\"
    assert lines["\\quad Gaussian head"] == "\\quad Gaussian head & \\textcolor{gray}{$-$0.1} & 2.24 \\\\"
    assert "\\textbf{1.92}" in lines["\\quad lognormal censored 1x"]


def test_main_writes_the_four_table_files(arms, sched, tmp_path):
    small, large, extra = arms
    out = tmp_path / "tables"
    pt.main(["--small", str(small), "--large", str(large), str(extra), "--sched", *map(str, sched), "--out", str(out)])
    assert sorted(p.name for p in out.iterdir()) == ["tab_budget.tex", "tab_cost.tex", "tab_sched.tex", "tab_slots8.tex"]
    assert "Log-normal" in (out / "tab_budget.tex").read_text()
    assert "lognormal censored 1x" in (out / "tab_sched.tex").read_text()
