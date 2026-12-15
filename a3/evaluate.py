from locked import *


def run(period):
    data, prices, libs = load(period)
    start = data["BTC"].t.iat[0]
    T = len(prices["BTC"])
    clock = pd.date_range(start, periods=T, freq="min")
    cut = np.r_[np.arange(1439, T, 1440), T - 1]
    cut = np.unique(cut)
    daily = {}
    cash = []
    attempts = []
    metrics = []
    monthly = []
    attrs = []
    diagnostics = []
    reject = []
    npool = {}
    for scenario, (delay, bp) in scenarios.items():
        for static in [False, True]:
            sig = signals(data, libs[static])
            pool = {k: plans(k, v, data, prices, delay, bp) for k, v in sig.items()}
            if scenario == "normal" and not static:
                for k, ps in pool.items():
                    f = data[{"E": "ETH", "B": "BTC", "S": "SOL"}[k[0]]]
                    for p in ps:
                        i = p.s // 60 - 1
                        end = i + 24
                        recovery = (
                            f.c.iat[end] / f.o.iat[i + 1] - 1 if end < len(f) else None
                        )
                        diagnostics.append(
                            dict(
                                **vars(p),
                                recovery24=recovery,
                                trend=f.trend.iat[i],
                                vol=f.risk.iat[i],
                            )
                        )
                for a, f in data.items():
                    f[
                        [
                            "t",
                            "trend",
                            "risk",
                            "zone",
                            "confluence",
                            "wick",
                            "lag24",
                            "accel",
                            "prob",
                        ]
                    ].to_csv(
                        out / f"{period}_{a}_state.csv.gz",
                        index=False,
                        compression={"method": "gzip", "mtime": 0},
                    )
            if static:
                targets = {
                    "S3": (["S3"], "solo"),
                    "S4": (["S4"], "solo"),
                    **{n: groups[n] for n in ("F1", "F2", "F3")},
                }
            else:
                targets = {**groups, **{k: ([k], "solo") for k in pool}}
            for name, (keys, rule) in targets.items():
                ident = name + ("_static" if static else "") + "_" + scenario
                stream = arrange(pool, keys)
                stats0, book, nav, held, pending, blocked = stats(stream, rule, prices)
                metrics.append(dict(name=ident, **stats0))
                if len(book):
                    book.insert(0, "model", ident)
                    cash.append(book)
                    for expert, g in book.groupby("key"):
                        attrs.append(
                            [ident, expert, len(g), (g.j >= 0).sum(), g.pnl.sum()]
                        )
                reject.extend([[ident, *r] for r in blocked])
                daily[ident] = nav[cut]
                if name in ("F1", "F2", "F3") and not static:
                    attempts.append(
                        pd.DataFrame(
                            dict(
                                name=ident,
                                time=clock[cut],
                                nav=nav[cut],
                                held=held[cut],
                                reserved=pending[cut],
                            )
                        )
                    )
    hold = np.mean(
        [p[cut, 3] / p[0, 0] * 0.9988 / 1.0012 for p in prices.values()], axis=0
    )
    daily["cash"] = np.ones(len(cut))
    daily["buy_hold"] = hold
    for r in metrics:
        if r["name"] in ["F1_normal", "F2_normal", "F3_normal"]:
            daily["matched_" + r["name"]] = 1 + r["usage"] * (hold - 1)
    df = pd.DataFrame(daily, index=clock[cut])
    df.to_csv(out / f"{period}_daily.csv")
    ends = df.resample("ME").last()
    (ends / ends.shift().fillna(1) - 1).to_csv(out / f"{period}_monthly.csv")
    pd.DataFrame(metrics).to_csv(out / f"{period}_metrics.csv", index=False)
    pd.DataFrame(attrs, columns="model expert orders fills pnl".split()).to_csv(
        out / f"{period}_attribution.csv", index=False
    )
    for name, table in [
        ("orders", pd.concat(cash)),
        (
            "rejected",
            pd.DataFrame(reject, columns="model strategy minute reason".split()),
        ),
        ("signals", pd.DataFrame(diagnostics)),
        ("daily_positions", pd.concat(attempts)),
    ]:
        table.to_csv(
            out / f"{period}_{name}.csv.gz",
            index=False,
            compression={"method": "gzip", "mtime": 0},
        )
    print(
        period,
        start,
        clock[-1],
        df.iloc[-1][["F1_normal", "F2_normal", "F3_normal", "buy_hold"]],
    )


if __name__ == "__main__":
    import sys

    run(sys.argv[1])
