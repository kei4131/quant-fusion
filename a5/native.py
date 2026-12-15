"""Keep AlphaMaster's own backtest output, including its raw log-PnL convention."""

from valuation import *
from backtest_viz import BacktestEngine


def run():
    seed()
    rows = []
    for assets, source, methods in [
        (coins, raw, names + ["seed_4132", "seed_4133"]),
        (["XAU"], gold, ["gold"]),
    ]:
        bundle = source()
        ts = bundle["time"][0].numpy()
        for label, year in [("2024-25", 1704067200), ("2026", 1767225600)]:
            idx = (ts >= year) & (
                ts < (1767225600 if label == "2024-25" else 1797303600)
            )
            if not idx.any():
                continue
            current = {k: v[:, idx].contiguous() for k, v in bundle.items()}
            features = MT5FeatureEngineer.compute_features(current)
            ppy = estimate_periods_per_year(current["time"])
            for method in methods:
                tokens = json.loads((R / f"{method}.json").read_text())["tokens"]
                for mode in (
                    ["cli", "panel"]
                    if len(assets) > 1 and method == "original"
                    else ["cli"]
                ):
                    for bp in [0, 3, 5, 12, 20]:
                        engine = BacktestEngine(
                            tokens, cost_rate=bp / 1.0e4, periods_per_year=ppy
                        )
                        if mode == "cli":
                            results = [
                                engine.run(
                                    {k: v[i : i + 1] for k, v in current.items()},
                                    features[i : i + 1],
                                    [a],
                                )[0]
                                for i, a in enumerate(assets)
                            ]
                        else:
                            results = engine.run(current, features, assets)
                        for r in results:
                            curve = np.r_[0, r.cum_pnl.astype(float)]
                            profits = sorted(t.pnl for t in r.trades if t.pnl > 0)
                            pos = r.position.astype(float)
                            turn = abs(np.diff(np.r_[0, pos]))
                            o = r.open.astype(float)
                            net = (
                                pos[:-2] * (o[2:] / o[1:-1] - 1) - turn[:-2] * bp / 1e4
                            )
                            net[-1] -= abs(pos[-3]) * bp / 1e4
                            nav = np.r_[1.0, np.cumprod(1 + net)]
                            rows.append(
                                dict(
                                    method=method,
                                    mode=mode,
                                    asset=r.symbol,
                                    period=label,
                                    bp=bp,
                                    total_return=r.total_return,
                                    reported_dd=r.max_drawdown,
                                    log_dd=(curve - np.maximum.accumulate(curve)).min(),
                                    trades=r.n_trades,
                                    avg_hold=r.avg_hold_bars,
                                    usage=abs(pos).mean(),
                                    win=r.win_rate,
                                    turnover=turn.sum(),
                                    top3=(
                                        sum(profits[-3:]) / sum(profits)
                                        if profits
                                        else None
                                    ),
                                    closed_net=nav[-1] - 1,
                                    closed_dd=(
                                        nav / np.maximum.accumulate(nav) - 1
                                    ).min(),
                                )
                            )
                print(label, method)
    pd.DataFrame(rows).to_csv(R / "native.csv", index=False)


if __name__ == "__main__":
    run()
