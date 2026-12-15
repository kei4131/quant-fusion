from pathlib import Path
import pandas as pd, numpy as np
import matplotlib.pyplot as plt, matplotlib.dates as md, matplotlib.ticker as mt

out = Path("a4/results")
d = pd.read_csv(out / "daily.csv", index_col=0, parse_dates=True)
s = pd.read_csv(out / "second_daily.csv", index_col=0, parse_dates=True)
fig, (ax, b) = plt.subplots(
    2, 1, figsize=(11, 6.8), height_ratios=[1.5, 1], sharex=True
)
fig.subplots_adjust(top=0.80, bottom=0.09, left=0.09, right=0.96, hspace=0.11)
fig.text(
    0.09,
    0.925,
    "A4   /   Rolling decisions on observed data",
    size=18,
    weight="bold",
    color="#162f43",
)
fig.text(
    0.09,
    0.87,
    "2024 – 15 Dec 2026 UTC    ·    Daily equity    ·    12 bp per side    ·    1 min delay, 5 bp penetration",
    size=11,
    color="#465b6d",
)
for y, c, name in [
    (d.F2, "#778798", "F2"),
    (d.core_change, "#bd6b2e", "Pause & resume"),
    (d.action_joint, "#1554ba", "Joint filter"),
    (s.normal_retest_always, "#008374", "Retest + S3"),
    (s.normal_retestQ_always, "#913f86", "Retest + quality"),
]:
    ax.plot(y.index, y, color=c, label=name, lw=1.65)
    b.plot(y.index, y / y.cummax().clip(lower=1) - 1, color=c, lw=1.15)
for a in [ax, b]:
    a.grid(axis="y", color="#e1e9f2")
    for year in [2025, 2026]:
        a.axvline(pd.Timestamp(str(year)), color="#aec2d5", ls="--", lw=0.8)
    a.margins(x=0)
    a.spines[:].set_visible(False)
    a.tick_params(length=0, labelcolor="#374c5b")
ax.set_ylabel("Equity, initial = 1")
b.set_ylabel("Daily drawdown")
ax.legend(frameon=False, ncol=5, loc="lower left", bbox_to_anchor=(0, 1), fontsize=9)
b.yaxis.set_major_formatter(mt.PercentFormatter(1, decimals=0))
b.xaxis.set_major_locator(md.MonthLocator(bymonth=[1, 4, 7, 10]))
b.xaxis.set_major_formatter(md.DateFormatter("%b %y"))
fig.savefig(out / "equity.png", dpi=150)
