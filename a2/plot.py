import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as md
import matplotlib.ticker as mt
from pathlib import Path

out = Path("a2/results")
data = pd.read_csv(out / "portfolio_daily.csv.gz", index_col=0, parse_dates=True)
fig, (a, b) = plt.subplots(2, 1, figsize=(11, 6), sharex=True, height_ratios=[2.4, 1])
fig.subplots_adjust(left=0.095, right=0.95, top=0.80, bottom=0.09, hspace=0.12)
fig.text(
    0.095, 0.924, "A2    |    Capital paths", size=18, weight="bold", color="#102733"
)
fig.text(
    0.095,
    0.866,
    "Exploratory replay   /   1 min delay   /   5 bp penetration   /   12 bp cost per side   /   UTC daily close",
    size=10.5,
    color="#406174",
)
for key, label, color in [
    ("A1_normal_half_listed", "A1 shallow, 50%", "#87929d"),
    ("rapid_normal_fixed_listed", "Rapid, fixed thirds", "#c96d14"),
    ("core_normal_half_listed", "Core, 50%", "#2170bd"),
    ("experts_normal_half_listed", "Experts, 50%", "#008467"),
]:
    y = data[key]
    a.plot(y.index, y, lw=1.5, label=label, color=color)
    b.plot(y.index, y / y.cummax().clip(lower=1) - 1, lw=1.0, color=color)
for ax in [a, b]:
    ax.spines[:].set_visible(False)
    ax.grid(axis="y", color="#dce4eb")
    ax.tick_params(length=0, labelcolor="#345460")
    ax.margins(x=0)
a.set_ylabel("Equity, initial = 1")
a.legend(frameon=False, loc="upper left", ncol=2, fontsize=9)
b.set_ylabel("Drawdown")
b.yaxis.set_major_formatter(mt.PercentFormatter(1, decimals=0))
b.xaxis.set_major_locator(md.MonthLocator(bymonth=[1, 4, 7, 10]))
b.xaxis.set_major_formatter(md.DateFormatter("%b %Y"))
fig.savefig(out / "equity.png", dpi=145)
