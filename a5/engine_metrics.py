from common import *


def summarize(a, route, rows, closes, lo, hi, cost, cap):
    g = rows[(rows.start >= lo) & (rows.start < hi)]
    t = g.dropna(subset=["fill"]).copy()
    assert (t.end < hi).all()
    unit = t.gross - t.feeR * t.relrisk * cost
    net = cap * unit
    capital = np.r_[1.0, np.cumprod(1 + net)]
    profit = capital[:-1] * net
    assert np.isclose(profit.sum(), capital[-1] - 1)
    nav = np.full(hi - lo, np.nan)
    use = np.zeros(hi - lo)
    for k, r in enumerate(t.itertuples()):
        i = int(r.fill)
        j = int(r.end)
        # At M15 closes, liquidate remaining units using the same indicative fee.
        px = closes[i : j + 1]
        entry = closes[i] / (1 + r.side * r.first_ret)
        size = np.ones(len(px))
        if pd.notna(r.half):
            size[int(r.half) - i :] = 0.5
        mtm = size * r.side * (px / entry - 1) + (size == 0.5) * r.half_ret
        mtm[-1] = r.gross
        nav[i - lo : j - lo + 1] = capital[k] * (
            1 + cap * (mtm - (2 + r.side * mtm) * cost / 1e4)
        )
        assert np.isclose(nav[j - lo], capital[k + 1])
        use[i - lo : j - lo + 1] = cap * size
    curve = np.r_[1.0, pd.Series(nav).ffill().fillna(1)]
    pos = profit[profit > 0]
    return dict(
        asset=a,
        route=route,
        period="2026" if lo else "2024-25",
        bp=cost,
        cap=cap,
        episodes=len(g),
        orders=g.placed.sum(),
        trades=len(t),
        buys=(t.side > 0).sum(),
        tp1=t.half.count(),
        avgR=(t.grossR - cost * t.feeR).mean(),
        net=capital[-1] - 1,
        dd=(curve / np.maximum.accumulate(curve) - 1).min(),
        mean_hours=(t.end - t["fill"] + 1).mean() / 4,
        usage=use.mean(),
        top3=pos.nlargest(3).sum() / pos.sum() if len(pos) else np.nan,
        stale=t.stale.mean(),
        open_past=(t.entry_gap > 0).mean(),
        avg_gap_bp=t.entry_gap.clip(lower=0).mean() * 1e4,
        mean_entry_bp=t.gross.mean() * 1e4,
    )


def run():
    out = []
    for a in coins:
        d = pd.concat(
            [pd.read_csv(R / f"{k}_{a}.csv.gz") for k in ["episodes", "guard"]]
        )
        closes = bars(a, 15).close.values
        for route, g in d.groupby("route"):
            for lo, hi in [(0, 70176), (70176, len(closes))]:
                for cost in [0, 5, 12, 20]:
                    for cap in ([1, 0.5] if route == "DummyDecider" else [1]):
                        out.append(summarize(a, route, g, closes, lo, hi, cost, cap))
    pd.DataFrame(out).to_csv(R / "engine.csv", index=False)
    gold = pd.read_csv(R / "gold.csv")
    z = []
    for (s, t), g in gold.groupby(["src", "tick"]):
        for bp in [0, 5, 12, 20]:
            z.append(
                dict(
                    source=s,
                    tick=t,
                    bp=bp,
                    n=g.R.count(),
                    mean_R=g.R.mean(),
                    mean_net_bp=1e4 * (g.gross - bp * g.fee_unit).mean(),
                )
            )
    pd.DataFrame(z).to_csv(R / "gold_summary.csv", index=False)


if __name__ == "__main__":
    run()
