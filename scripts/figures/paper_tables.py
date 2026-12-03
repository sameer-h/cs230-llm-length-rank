"""LaTeX tables for the final report.

    python -m scripts.figures.paper_tables --small <arm analysis dirs, 40,000 budget> \
        --large <arm analysis dirs, 160,000 budget> --sched <sched analysis dirs> --out tables
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

HEADS = {"dist": "64-bin (ours)", "gaussian": "Gaussian", "lognormal": "Log-normal", "tie": "TIE", "l1": "L1"}
ARMS = {"1x": (1, "40{,}000", "160{,}000"), "4x": (4, "10{,}000", "40{,}000"), "20x": (20, "2{,}000", "8{,}000")}
PREDICTORS = {"gaussian_1x": "Gaussian head", "lognormal_1x": "Log-normal head", "dist_4x": "64-bin trained on 4x",
              "dist_20x": "64-bin trained on 20x"}
CELL = ["rho", "n_slots", "prefill_cost"]
LOADS = [0.5, 0.7, 0.8, 0.9, 0.95]
MAIN = [("fcfs", "FCFS"), ("tie", "TIE~\\cite{zheng2026tie}"), ("ltr", "LTR~\\cite{fu2024efficient}"),
        ("mean64", "64-bin mean, no preemption"), None, ("l1_preempt", "Preemptive L1"),
        ("gittins", "\\textbf{Gittins, 64-bin (ours)}"), None, ("gittins_loadcharge", "\\quad load charge"),
        ("gittins_owncharge", "\\quad own charge"), ("gittins_nocharge", "\\quad no charge"),
        ("fair_S4", "\\quad with deadline, $S=4$"), ("fair_S2", "\\quad with deadline, $S=2$"),
        ("fair_S1", "\\quad with deadline, $S=1$")]
COST = [("l1_preempt", "Preemptive L1"), ("gittins", "Gittins, queue charge (ours)"),
        ("gittins_loadcharge", "Gittins, load charge"), ("ltr", "LTR"), ("oracle_srpt", "Oracle")]
SLOTS8 = [("fcfs", "FCFS"), ("tie", "TIE"), ("ltr", "LTR"), ("l1_preempt", "Preemptive L1"),
          ("gittins", "Gittins, 64-bin (ours)")]
BUDGET_CAPTION = (
    "Test results on 1{,}000 held-out prompts $\\times$ 20 responses, mean over three seeds ($\\pm$ standard "
    "deviation for CRPS), for a budget of 40{,}000 and of 160{,}000 training generations. The last four columns are "
    "for the larger budget: pinball loss at the 95th percentile, coverage of the central 90\\% interval (nominal 90), "
    "the share of responses at or below the predicted 95th percentile (nominal 95) and Kendall's $\\tau_b$. L1 "
    "predicts a point, scored as a point mass.")
SCHED_CAPTION = (
    "Scheduling on one decode slot at the measured recompute cost $c=0.015$, with predictors trained on the "
    "160{,}000-generation arms: mean over 15 workloads. Left: change in mean latency against non-preemptive L1 "
    "ordering (gray: the 95\\% interval contains zero). Right: mean slowdown of the worst length decile (bold: at "
    "or under the fairness line). Indented rows change one thing about our scheduler.")


def load_arms(dirs) -> pd.DataFrame:
    """Arm study summaries, one row per head and arm."""
    frames = [pd.read_csv(Path(d) / "summary.csv") for d in dirs]
    return pd.concat(frames, ignore_index=True).drop_duplicates(["head", "arm"]).set_index(["head", "arm"])


def _plain(name: str) -> str:
    return name.replace("_", " ")


def _pct(x) -> str:
    return "--" if pd.isna(x) else f"{100 * x:.1f}"


def _crps(row, best: float) -> str:
    if row is None:
        return "--"
    mean = f"{row['crps_mean']:.1f}"
    return ("\\textbf{%s}" % mean if row["crps_mean"] == best else mean) + f" $\\pm$ {row['crps_sd']:.1f}"


def budget_table(small: pd.DataFrame, large: pd.DataFrame) -> str:
    """Prediction results for both budgets."""
    found = large.index.get_level_values("head").unique()
    heads = [h for h in HEADS if h in found and h != "l1"] + sorted(h for h in found if h not in HEADS)
    heads += ["l1"] if "l1" in found else []
    lines = []
    for head in heads:
        arms = [a for a in ARMS if (head, a) in large.index]
        for k, arm in enumerate(arms):
            reps, n_small, n_large = ARMS[arm]
            a = small.loc[(head, arm)] if (head, arm) in small.index else None
            b = large.loc[(head, arm)]
            lines.append(f"    {HEADS.get(head, _plain(head)) if k == 0 else ''} & $\\times${reps} & {n_small} & "
                         f"{_crps(a, small['crps_mean'].min())} & {n_large} & {_crps(b, large['crps_mean'].min())} & "
                         f"{b['pinball_95_mean']:.1f} & {_pct(b['coverage_90_mean'])} & {_pct(b['below_q95_mean'])} & "
                         f"{b['kendall_tau_b_mean']:.3f} \\\\")
        lines.append("    \\midrule")
    return "\n".join([
        "\\begin{table}[t]", "  \\caption{%s}" % BUDGET_CAPTION, "  \\label{tab:budget}", "  \\centering", "  \\small",
        "  \\setlength{\\tabcolsep}{4pt}", "  \\begin{tabular}{llrcrccccc}", "    \\toprule",
        "    & & \\multicolumn{2}{c}{40{,}000 generations} & \\multicolumn{6}{c}{160{,}000 generations} \\\\",
        "    \\cmidrule(lr){3-4} \\cmidrule(lr){5-10}",
        "    Head & Resp. & Prompts & CRPS $\\downarrow$ & Prompts & CRPS $\\downarrow$ & Pinball $\\downarrow$ & Cov. & "
        "$\\le q_{95}$ & $\\tau_b$ $\\uparrow$ \\\\", "    \\midrule", *lines[:-1], "    \\bottomrule", "  \\end{tabular}",
        "\\end{table}", ""])


def load_sched(dirs) -> pd.DataFrame:
    """Scheduling summaries with the change against L1 ordering in percent."""
    frames = []
    for d in dirs:
        summary = pd.read_csv(Path(d) / "summary.csv")
        paired = pd.read_csv(Path(d) / "paired.csv")[CELL + ["policy", "change", "change_lo", "change_hi"]]
        frames.append(summary.merge(paired, on=CELL + ["policy"], how="left"))
    out = pd.concat(frames, ignore_index=True).drop_duplicates(CELL + ["policy"]).reset_index(drop=True)
    out[["change", "change_lo", "change_hi"]] *= 100
    return out


def predictor_rows(df: pd.DataFrame) -> list[tuple[str, str]]:
    """Rows for our scheduler run with another predictor."""
    keys = [p[len("gittins_"):] for p in df["policy"].unique()
            if p.startswith("gittins_") and not p.endswith("charge") and p != "gittins_tie_20x"]
    keys = [k for k in PREDICTORS if k in keys] + sorted(k for k in keys if k not in PREDICTORS)
    return [(f"gittins_{k}", "\\quad " + PREDICTORS.get(k, _plain(k))) for k in keys]


def _slow(x: float) -> str:
    return f"{x:.0f}" if x >= 100 else f"{x:.1f}" if x >= 10 else f"{x:.2f}"


def _change(r) -> str:
    if pd.isna(r["change"]):
        return "--"
    text = f"{r['change']:+.1f}".replace("-", "$-$").replace("+", "$+$")
    return text if r["change_lo"] > 0 or r["change_hi"] < 0 else "\\textcolor{gray}{%s}" % text


def sched_table(df: pd.DataFrame, slots: int, cost: float, rows, caption: str, label: str, loads=LOADS) -> str:
    """One scheduling table: latency change and worst-decile slowdown at each load."""
    cell = df[(df["n_slots"] == slots) & np.isclose(df["prefill_cost"], cost)].set_index(["policy", "rho"])
    loads = [rho for rho in loads if rho in cell.index.get_level_values("rho")]
    lines = []
    for row in rows:
        if row is None:
            lines.append("    \\midrule")
        elif all((row[0], rho) in cell.index for rho in loads):
            picked = [cell.loc[(row[0], rho)] for rho in loads]
            worst = [("\\textbf{%s}" if r["worst_decile_slowdown"] <= 1.0001 / (1 - rho) else "%s")
                     % _slow(r["worst_decile_slowdown"]) for r, rho in zip(picked, loads)]
            lines.append(f"    {row[1]} & {' & '.join(_change(r) for r in picked)} & {' & '.join(worst)} \\\\")
    n, head = len(loads), " & ".join(f"{100 * r:.0f}" for r in loads)
    return "\n".join([
        "\\begin{table}[t]", "  \\caption{%s}" % caption, "  \\label{%s}" % label, "  \\centering", "  \\small",
        "  \\setlength{\\tabcolsep}{4pt}", "  \\begin{tabular}{l%s}" % ("r" * 2 * n), "    \\toprule",
        "    & \\multicolumn{%d}{c}{Mean latency vs.\\ L1 ordering (\\%%)} & "
        "\\multicolumn{%d}{c}{Slowdown of the worst decile} \\\\" % (n, n),
        "    \\cmidrule(lr){2-%d} \\cmidrule(lr){%d-%d}" % (n + 1, n + 2, 2 * n + 1),
        f"    Load (\\%) & {head} & {head} \\\\", "    \\midrule",
        "    Fairness line $1/(1-\\rho)$ & %s & %s \\\\" % (" & ".join([""] * n), " & ".join(_slow(1 / (1 - r)) for r in loads)),
        "    \\midrule", *lines, "    \\bottomrule", "  \\end{tabular}", "\\end{table}", ""])


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--small", nargs="*", default=[])
    parser.add_argument("--large", nargs="*", default=[])
    parser.add_argument("--sched", nargs="*", default=[])
    parser.add_argument("--out", default="tables")
    parser.add_argument("--cost", type=float, default=0.015)
    args = parser.parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if args.large:
        large = load_arms(args.large)
        small = load_arms(args.small) if args.small else large.iloc[:0]
        (out / "tab_budget.tex").write_text(budget_table(small, large))
    if args.sched:
        df = load_sched(args.sched)
        others, oracle = predictor_rows(df), ("oracle_srpt", "Oracle (true lengths)")
        (out / "tab_sched.tex").write_text(
            sched_table(df, 1, args.cost, [*MAIN, *others, None, oracle], SCHED_CAPTION, "tab:sched"))
        short = [0.7, 0.9, 0.95]
        costs = sorted(c for c in df.loc[df["n_slots"] == 1, "prefill_cost"].unique() if not np.isclose(c, args.cost))
        (out / "tab_cost.tex").write_text("\n".join(
            sched_table(df, 1, c, COST, f"One decode slot, recompute cost $c={c:g}$. Columns as in Table~\\ref{{tab:sched}}.",
                        "tab:cost" + str(float(c)).replace(".", ""), short) for c in costs))
        heads = [r for r in others if r[0] in ("gittins_gaussian_1x", "gittins_lognormal_1x")]
        (out / "tab_slots8.tex").write_text(sched_table(
            df, 8, args.cost, [*SLOTS8, *heads, ("oracle_srpt", "Oracle")],
            f"Eight decode slots, recompute cost $c={args.cost:g}$. Columns as in Table~\\ref{{tab:sched}}.",
            "tab:slots8", short))


if __name__ == "__main__":
    main()
