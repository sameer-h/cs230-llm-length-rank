"""Figure 1a: calibration error of the distribution head's central intervals (observed coverage
minus nominal level, in percentage points) on logged Vicuna-13B replies and on Qwen2.5-1.5B
generations (1x arm), from each run's coverage_curve.csv."""
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

logs_csv, qwen_csv, out_base = sys.argv[1], sys.argv[2], sys.argv[3]
for f in font_manager.findSystemFonts():
    if "Inter-Regular" in f:
        font_manager.fontManager.addfont(f)
plt.rcParams.update({"font.family": "Inter", "font.size": 8, "axes.labelsize": 8,
                     "legend.fontsize": 6.5, "xtick.labelsize": 7, "ytick.labelsize": 7,
                     "pdf.fonttype": 42})
INK, MUTED, GRID = "#1f1e1c", "#52514e", "#e6e5e1"
SERIES = [("Qwen2.5-1.5B (20 answers per prompt)", qwen_csv, "#eb6834", "s"),
          ("Vicuna-13B logs (1 reply per prompt)", logs_csv, "#2a78d6", "o")]

fig, ax = plt.subplots(figsize=(2.6, 2.5), constrained_layout=True)
ax.axhline(0, color="#9a9893", linestyle=(0, (4, 3)), linewidth=1.0, zorder=1)
ax.text(97, -0.35, "perfect calibration", ha="right", va="top", fontsize=6.5, color=MUTED)
for name, path, color, marker in SERIES:
    d = pd.read_csv(path).sort_values("level")
    x = 100 * d["level"].to_numpy()
    gap = 100 * (d["coverage"].to_numpy() - d["level"].to_numpy())
    ax.plot(x, gap, color=color, linewidth=2.0, marker=marker, markersize=3.6,
            markeredgecolor="white", markeredgewidth=0.6, label=name, zorder=3)
ax.set_xlim(0, 100); ax.set_ylim(-2, 6)
ax.set_xticks(np.arange(0, 101, 20)); ax.set_yticks(np.arange(-2, 7, 2))
ax.yaxis.set_major_formatter(lambda v, _: f"{v:+.0f}" if v else "0")
ax.grid(color=GRID, linewidth=0.6); ax.set_axisbelow(True)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
for s in ("left", "bottom"):
    ax.spines[s].set_color(INK); ax.spines[s].set_linewidth(0.8)
ax.tick_params(colors=INK, length=2.5, width=0.6)
ax.set_xlabel("Nominal central-interval level (%)", color=INK)
ax.set_ylabel("Observed minus nominal coverage (points)", color=INK)
leg = ax.legend(loc="upper left", frameon=False, handlelength=1.8, borderaxespad=0.2)
for t in leg.get_texts():
    t.set_color(INK)
for ext in ("pdf", "png"):
    fig.savefig(f"{out_base}.{ext}", dpi=250, bbox_inches="tight", pad_inches=0.02)
