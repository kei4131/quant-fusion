from pathlib import Path
import pandas as pd, numpy as np, hashlib
from economy import out, ends, T
from learn import root

for line in (out / "early.sha256").read_text().splitlines():
    digest, url = line.split()
    assert (
        hashlib.sha256(
            (Path("cache/a4/early") / Path(url).name).read_bytes()
        ).hexdigest()
        == digest
    )
for asset in ["BTC", "ETH"]:
    fits = pd.read_csv(root / (asset + "_fit.csv"))
    assert (fits.latest_mature <= fits.cutoff).all()
b = pd.read_csv(out / "controls.csv")
assert len(b) == 88 and np.allclose(b.A3, b.replay)
assert len(pd.read_csv(out / "placebo.csv.gz")) == 3618
summaries = []
for tag, prefix, metric in [
    ("initial", "", "metrics"),
    ("stress", "second_", "second"),
    ("update", "refit_", "refits"),
    ("ablation", "support_", "support"),
]:
    m = pd.read_csv(out / (metric + ".csv"))
    g = pd.read_csv(out / (prefix + "orders.csv.gz"))
    daily = pd.read_csv(out / (prefix + "daily.csv"), index_col=0)
    assert len(daily) == 1080
    assert ((g.j < 0) | ((g.post <= g.j) & (g.j < g.end))).all()
    assert (g.end <= T).all() and (g.end > g.s).all()
    filled = g.j >= 0
    assert np.allclose(
        g.net[filled], g.sell[filled] / g.p[filled] * 0.9988 / 1.0012 - 1
    )
    assert np.allclose(g.net * g.budget, g.pnl)
    for k, h in g.groupby(["model", "a"]):
        assert (h.s.values[1:] >= h.end.values[:-1]).all()
    for name, h in g.groupby("model"):
        movement = (
            pd.concat(
                [
                    pd.Series(-h.budget.values, index=h.s),
                    pd.Series((h.budget + h.pnl).values, index=h.end),
                ]
            )
            .groupby(level=0)
            .sum()
        )
        assert (movement.cumsum() + 1).min() > -1e-8
        assert np.isclose(movement.sum() + 1, daily[name].iat[-1])
    tab = m[m.period == "all"].set_index("model").copy()
    for fee in ("r0", "r5", "r12", "r20"):
        z = m.pivot(columns="period", index="model", values=fee)
        assert np.allclose((z.filter(regex="Q") + 1).prod(axis=1), z["all"] + 1)
        assert np.allclose((z[["2024", "2025", "2026"]] + 1).prod(axis=1), z["all"] + 1)
        if fee == "r12":
            assert np.allclose(daily.iloc[-1][z.index], 1 + z["all"])
            tab["worst_quarter"] = z.filter(regex="Q").idxmin(axis=1)
            tab["worst_q_return"] = z.filter(regex="Q").min(axis=1)
            tab["positive_quarters"] = (z.filter(regex="Q") > 0).sum(axis=1)
            for y in ("2024", "2025", "2026"):
                tab[y] = z[y]
    if tag == "initial":
        base = tab.loc["F2", "r12"]
        third = tab.loc["thirds", "r12"]
    tab["vs_standard_F2"] = tab.r12 - base
    tab["vs_standard_thirds"] = tab.r12 - third
    summaries.append(tab.assign(stage=tag))
    print(tag, len(tab), len(g))
assert np.isclose(
    summaries[0].loc["action_joint", "r12"], summaries[2].loc["both_new", "r12"]
)
assert np.isclose(
    summaries[1].loc["normal_retest_always", "r12"], summaries[2].loc["test_new", "r12"]
)
pd.concat(summaries).to_csv(out / "summary.csv")
