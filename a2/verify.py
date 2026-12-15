from allocate import *
from program import inputs, vm
import json


def read(file):
    return pd.read_csv(out / file)


def check():
    candidates = read("candidates.csv").set_index("name")
    eq = pd.read_csv(out / "daily.csv", index_col=0)
    positions = read("orders.csv.gz")
    portfolios = read("portfolio.csv").set_index("name")
    curves = pd.read_csv(out / "portfolio_daily.csv.gz", index_col=0)
    cash = read("cash.csv.gz")
    for name, g in cash.groupby("name"):
        flow = np.zeros(T + 1)
        np.add.at(flow, g.signal, -g.reserved)
        np.add.at(flow, g.end, g.received)
        money = 1 + np.cumsum(flow)
        assert money.min() > -1e-8 and abs(money[-1] - curves[name].iloc[-1]) < 1e-8
        assert abs(money[-1] - 1 - portfolios.loc[name, "r12"]) < 1e-8
    for group, keys in sets.items():
        if group == "experts":
            continue
        for sc, suffix in [("normal", "1_5"), ("hard", "5_10"), ("severe", "15_20")]:
            assert np.allclose(
                curves[f"{group}_{sc}_fixed_listed"],
                eq[[k + "_" + suffix for k in keys]].mean(axis=1),
            )
    for name, g in positions.groupby("name"):
        assert np.all(g.signal < g.end)
        assert (g.weight.groupby(g.signal).sum() <= 1.0000001).all()
        assert np.all(g["fill"].dropna() >= g.signal[g["fill"].notna()])
        z = g[g["fill"].notna()]
        assert (z["fill"] < z.end).all()
        for b in (0, 5, 12, 20):
            r = (
                ((z.sell / z.price * (10000 - b) / (10000 + b) - 1) * z.weight)
                .groupby(z.signal)
                .sum()
            )
            assert abs((1 + r).prod() - 1 - candidates.loc[name, f"r{b}"]) < 1e-8
    for a in ["BTC", "ETH", "SOL"]:
        g = read(a + "_orders.csv.gz")
        assert (
            g.groupby("name")
            .signal.nunique()
            .reindex(read(a + ".csv").name, fill_value=0)
            .values
            == read(a + ".csv").orders.values
        ).all()
        assert (g.groupby(["name", "signal"]).weight.sum() <= 1 + 1e-9).all()
    assert np.allclose(
        candidates.loc[["E1_1_5", "B1_1_5", "S1_1_5"], "r12"],
        [0.8989002995, 0.5061133769, 0.3995953451],
    )
    a1 = pd.read_csv("a1/results/daily.csv", index_col=0)
    assert np.allclose(a1.shallow_fixed_EBS, curves.A1_normal_fixed_listed)
    assert np.allclose(a1.shallow_half_EBS, curves.A1_normal_half_listed)
    cards = pd.read_csv("../quant-ai/a2/results/mature.csv")
    assert (cards.idx > cards["last"] + 27).all()
    ticks = read("ticks.csv")
    assert np.allclose(ticks.minute, np.floor(ticks.first_seconds / 60), equal_nan=True)
    b = pd.read_pickle("cache/BTC.pkl")
    x = inputs(b)
    y = inputs(b.iloc[:33000])
    for expr in pd.read_csv("../quant-ai/a2/results/winners.csv").formula.unique():
        assert np.allclose(vm(expr.split(), x)[:33000], vm(expr.split(), y))
    M = universe()
    spec = specs(M)
    for sc, delay, bp in [("normal", 1, 5), ("hard", 5, 10), ("severe", 15, 20)]:
        stream = sorted(
            [
                (k, o)
                for k in ["E1", "E7", "B2", "S3"]
                for o in build(spec[k], delay, bp)
            ],
            key=lambda pair: pair[1].s,
        )
        for rule in ["half", "fixed", "risk"]:
            _, nav, entries = sim(M, stream, rule, 12, True)
            assert np.allclose(nav, curves[f"experts_{sc}_{rule}_listed"])
    # Sample leg path with staggered entries and exits, one unused tranche.
    dummy = Order(
        "ETH", 0, 30, [(1, 100, 0.25, 100, 110), (2, 99, 0.25, 120, 101)], 0, 0
    )
    dummyMarket = type("Simple", (), {"c": np.full(200, 100.0)})()
    stats, _ = evaluate([dummy], dummyMarket, True)
    assert np.isclose(stats["r0"], 0.25 * (0.1 + 101 / 99 - 1))
    print(
        "A1 baselines, model causality, data maturity, all cash and order ledgers, simplified portfolios OK"
    )


if __name__ == "__main__":
    check()
