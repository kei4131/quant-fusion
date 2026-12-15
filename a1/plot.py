import matplotlib.pyplot as plt
import matplotlib.dates as dates
import pandas as pd
from matplotlib.ticker import PercentFormatter

d = pd.read_csv("a1/results/daily.csv", index_col=0, parse_dates=True)
fig, (a, b) = plt.subplots(2, 1, figsize=(10, 5.7), height_ratios=[2, 1], sharex=True)
fig.subplots_adjust(left=0.09, right=0.965, bottom=0.1, top=0.8, hspace=0.12)
fig.text(
    0.09, 0.925, "A1  /  Capital allocation", size=19, weight="bold", color="#182837"
)
fig.text(
    0.09,
    0.87,
    "Daily close  ·  Initial capital 1.00  ·  12 bp per side  ·  2024–25 exploration",
    size=11,
    color="#435267",
)
for key, label, col in [
    ("matched_fixed_EBS", "A0 matched", "#818da1"),
    ("dynamic_fixed_EBS", "A1 fixed", "#1569ad"),
    ("dynamic_half_EBS", "A1 shared 50%", "#00846c"),
    ("dynamic_full_EBS", "A1 shared 100%", "#c56324"),
]:
    y = d[key]
    a.plot(d.index, y, color=col, lw=1.5, label=label)
    b.plot(d.index, y / y.cummax().clip(lower=1) - 1, color=col, lw=1.1)
for ax in (a, b):
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, labelcolor="#45586c")
    ax.grid(axis="y", color="#dbe4ed")
    ax.margins(x=0)
a.legend(loc="upper left", frameon=False, ncol=2, fontsize=9)
a.set_ylabel("Equity")
b.set_ylabel("Drawdown")
b.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
b.xaxis.set_major_locator(dates.MonthLocator(bymonth=[1, 4, 7, 10]))
b.xaxis.set_major_formatter(dates.DateFormatter("%b %Y"))
fig.savefig("a1/results/equity.png", dpi=155)
