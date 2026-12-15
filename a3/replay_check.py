from locked import *

data, prices, libs = load("history")
old = pd.read_csv("a2/results/cash.csv.gz")
tab = pd.read_csv("a2/results/freeze.csv")
orders = pd.read_csv("a2/results/orders.csv.gz")
curves = pd.read_csv("a2/results/portfolio_daily.csv.gz", index_col=0)
sig = signals(data, libs[False])
audit = []
for scenario, (delay, bp) in scenarios.items():
    pool = {
        k: plans(k, sig[k], data, prices, delay, bp, True) for k in config["strategies"]
    }
    fresh = {k: plans(k, sig[k], data, prices, delay, bp) for k in pool}
    for k in pool:
        g = orders[orders.name == f"{k}_{delay}_{bp}"]
        b = account(pool[k], "solo", prices, detail=True)[0]
        assert (
            np.array_equal(b.s, g.signal)
            and np.array_equal(b.j, g["fill"].fillna(-1))
            and np.array_equal(b.end, g.end)
        )
        assert np.allclose(b.p[b.j >= 0], g.price.dropna()) and np.allclose(
            b.sell[b.j >= 0], g.sell.dropna()
        )
    for name, (keys, rule) in list(groups.items())[:3]:
        group = list(config["portfolios"])[int(name[1]) - 1]
        key = group.replace("_", "_" + scenario + "_") + "_listed"
        g = old[old.name == key]
        t = tab[(tab.name == group) & (tab.scenario == scenario)].iloc[0]
        stream = arrange(pool, keys)
        row, b, nav, *_ = stats(stream, rule, prices)
        assert (
            np.array_equal(b.key, g.strategy)
            and np.array_equal(b.s, g.signal)
            and np.array_equal(b.j, g.buy.fillna(-1))
            and np.array_equal(b.end, g.end)
        )
        assert np.allclose(b.capital, g.reserved) and np.allclose(
            b.pnl, g.received - g.reserved
        )
        assert np.allclose(nav[1439::1440], curves[key])
        delta = max(
            abs(row[x] - t[x]) for x in ["r0", "r5", "r12", "r20", "dd", "usage", "be"]
        )
        assert delta < 1e-8
        live = account(arrange(fresh, keys), rule, prices)
        audit.append(
            dict(
                model=name,
                scenario=scenario,
                orders=len(b),
                fills=row["n"],
                net=row["r12"],
                max_error=delta,
                without_tail_filter=live,
            )
        )
pd.DataFrame(audit).to_csv(out / "replay.csv", index=False)
print(pd.DataFrame(audit))
