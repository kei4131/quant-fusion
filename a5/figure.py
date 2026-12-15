"""Recreate the comparison from derived tables. No market inputs."""

from common import R, pd, np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

ink = "#182c43"
muted = "#516a7a"
colors = ["#087e78", "#9f5183", "#c65029"]
plt.rcParams.update(
    {
        "font.family": ["Noto Sans CJK JP", "DejaVu Sans"],
        "font.size": 11,
        "text.color": ink,
        "axes.labelcolor": muted,
        "xtick.color": muted,
        "ytick.color": muted,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "axes.spines.bottom": False,
    }
)
fig, (a, b) = plt.subplots(
    1, 2, figsize=(13.8, 5.3), gridspec_kw={"width_ratios": [1.12, 1]}
)
fig.subplots_adjust(left=0.07, right=0.972, wspace=0.24, bottom=0.21, top=0.74)
fig.text(
    0.04, 0.9, "同一公式，标准化范围改变了 SOL 的收益方向", fontsize=20, weight="bold"
)
fig.text(
    0.04,
    0.82,
    "AlphaMaster   /   三币联合训练  ·  主种子 4131  ·  2026 年已观察区间  ·  逐币独立本金",
    color=muted,
    fontsize=11.5,
)
d = pd.read_csv(R / "native.csv").query("period=='2026' and method=='original'")
for axis in [a, b]:
    axis.set_axisbelow(True)
    axis.grid(axis="y", color="#dfe7ea", lw=0.9)
    axis.axhline(0, color="#68808a", lw=0.9)
    axis.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    axis.tick_params(length=0, pad=6)
for i, (key, title) in enumerate([("cli", "逐币计算"), ("panel", "三币截面")]):
    f = d[d["mode"] == key]
    pct = (
        f[f.bp == 12].set_index("asset").loc[["BTC", "ETH", "SOL"], "closed_net"].values
    )
    x = np.arange(3) + 0.18 * (2 * i - 1)
    a.bar(x, pct, width=0.323, color=colors[i])
    for v, u in zip(x, pct):
        a.text(
            v,
            u + np.sign(u) * 0.025,
            f"{u:+.1%}",
            ha="center",
            va="bottom" if u > 0 else "top",
            fontsize=10,
            color=colors[i],
        )
    z = f[f.asset == "SOL"]
    b.plot(z.bp, z.closed_net, "o-", lw=2.5, markersize=6, color=colors[i], label=title)
a.set_xticks(range(3), ["BTC", "ETH", "SOL"])
a.set_ylim(-0.85, 0.6)
a.set_title("单边 12 bp 下的累计净收益", loc="left", fontsize=13, pad=10)
b.set_title("SOL 的单边成本敏感性", loc="left", fontsize=13, pad=10)
b.set_xticks([0, 3, 5, 12, 20])
b.set_ylim(-0.8, 1.9)
b.set_xlabel("单边费用（bp）")
b.legend(frameon=False, loc="upper right")
fig.text(
    0.04,
    0.048,
    "只改变送入 StackVM 的资产维度。两条路径均按原回测仓位换算简单收益、双边扣费、期末清仓。未计借币与资金费。",
    color=muted,
    fontsize=10,
)
fig.savefig(R / "scope.png", dpi=150, facecolor="white")
