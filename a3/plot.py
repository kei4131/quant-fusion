import matplotlib.pyplot as plt, matplotlib.dates as md, matplotlib.ticker as mt
import pandas as pd
from pathlib import Path

out = Path("a3/results")
d = pd.read_csv(out / "evaluation_daily.csv", index_col=0, parse_dates=True)
fig, (ax, b) = plt.subplots(2, 1, figsize=(11, 6.3), sharex=True, height_ratios=[2, 1])
fig.subplots_adjust(left=0.09, right=0.965, top=0.79, bottom=0.08, hspace=0.13)
fig.text(
    0.09,
    0.929,
    "A3    /    Frozen portfolios in 2026",
    size=18,
    weight="bold",
    color="#152e48",
)
fig.text(
    0.09,
    0.873,
    "1 Jan – 15 Dec, 02:59 UTC     •     12 bp per side    /    1 min delay    /    5 bp penetration    /    daily close",
    size=10.5,
    color="#40576a",
)
for k, label, color in [
    ("matched_F2_normal", "Exposure-scaled hold", "#8593a3"),
    ("F1_normal", "F1  fixed thirds", "#0b947d"),
    ("F3_normal", "F3  experts", "#bf6530"),
    ("F2_normal", "F2  primary", "#234faa"),
]:
    y = d[k]
    ax.plot(y.index, y, label=label, lw=2.1 if k == "F2_normal" else 1.35, color=color)
    b.plot(y.index, y / y.cummax().clip(lower=1) - 1, lw=1.25, color=color)
for a in (ax, b):
    a.spines[:].set_visible(False)
    a.grid(axis="y", color="#dae4ea")
    a.margins(x=0)
    a.tick_params(length=0, labelcolor="#3e5667")
ax.axhline(1, color="#a4b8bf", ls="--", lw=0.8)
ax.legend(ncol=4, loc="lower left", frameon=False, fontsize=9)
ax.set_ylim(0.635, 1.115)
ax.set_ylabel("Equity, initial = 1")
b.set_ylabel("Drawdown")
b.yaxis.set_major_formatter(mt.PercentFormatter(1, decimals=0))
b.xaxis.set_major_locator(md.MonthLocator())
b.xaxis.set_major_formatter(md.DateFormatter("%b"))
fig.savefig(out / "curve.png", dpi=155)
