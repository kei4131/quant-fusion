"""Native Binance replay, rolling cards and a diagnostic using past action credit."""

from trader import *
import os
from sim import data as D
from sim.ai_decider import AIDecider
from sim.card_features import features, similarity
from microstructure import replay
from sklearn.metrics import roc_auc_score


def prepare(a):
    paths = (
        sorted(Path("cache/a1").glob(a + "USDT-1m*.zip"))
        + sorted(Path("cache/a3").glob(a + "USDT-1m*.zip"))
        + sorted(Path("cache/a3").glob(a + "-1m*.json"))
    )
    out = []
    for p in paths:
        x = (
            pd.read_csv(p, header=None, usecols=[0, 5, 8, 9])
            if p.suffix == ".zip"
            else pd.DataFrame(json.loads(p.read_bytes()))[[0, 5, 8, 9]]
        )
        x[0] //= 10**6 if x[0].iat[0] > 1e14 else 1000
        out.append(x.astype({5: float, 8: int, 9: float}))
    x = pd.concat(out, ignore_index=True)
    assert np.array_equal(x[0], np.arange(1704067200, 1797303600, 60))
    f = x.groupby(x.index // 15).agg({0: "first", 5: "sum", 8: "sum", 9: "sum"})
    d = bars(a, 15).copy()
    assert np.array_equal(f[0], d.time) and np.allclose(f[5], d.tick_volume)
    d.time *= 1000
    d["end"] = d.time + 899999
    d["unused"] = ""
    d["count"] = f[8]
    d["buy"] = f[9]
    path = K / (a + "15_flow.csv")
    d.to_csv(path, index=False, header=False)
    market = "binance_spot", a + "USDT"
    assert replay.import_klines(path, *market, "15m") == len(d)
    os.environ["TRADER_REPLAY_SOURCE"], os.environ["TRADER_REPLAY_SYMBOL"] = market
    df = trader(a)
    for m, g in [(15, df), (60, D.load_h1())]:
        expected = bars(a, m)
        assert np.allclose(g[expected.columns], expected, rtol=1e-12, atol=1e-12)
    return df


def ids(items):
    return {z["card_id"] for z in items}


def run(a):
    os.environ["TRADER_SNAPSHOT_DB"] = str((K / "market.sqlite3").absolute())
    df = prepare(a)
    obs = AIDecider()
    rows = []
    with tempfile.TemporaryDirectory() as td:
        storage(Path(td))
        for i in range(288, len(df), 96):
            r, ep = episode(df, i, a, DummyDecider)
            for c in cards.extract_cards_from_episode(dataclasses.asdict(ep), df):
                j = c["meta"]["bar_index"]
                t = c["meta"]["decision_time"]
                obs._observe(df.iloc[: j + 1])
                ctx = obs.market_context
                assert (
                    ctx["available_ms"] == 1000 * t
                    and ctx["flow"]["available"]
                    and ctx["profile"]
                )
                assert obs._extra("plan") and obs._extra("decide")
                c["market_context"] = ctx
                selected = cards.pick_cards(c["cycle"], t, ctx)
                old = cards.pick_cards(c["cycle"], t)
                assert all(p["meta"]["end_time"] < t for p in selected)
                if len(selected) >= 10 and c["credit_R"] is not None:
                    q = features(ctx)

                    def credit(pool, weighted=False):
                        w = np.array([1.0] * len(pool))
                        if weighted:
                            for k, z in enumerate(pool):
                                age = (t - z["meta"]["decision_time"]) / 3600
                                dist = 1 - similarity(q, features(z["market_context"]))
                                w[k] = np.exp2(-age / 4380) / (0.1 + dist)
                        return np.average([z["credit_R"] for z in pool], weights=w)

                    rows.append(
                        dict(
                            asset=a,
                            period="2026" if i >= 70176 else "2024-25",
                            bar=j,
                            n=len(selected),
                            changed=ids(selected) != ids(old),
                            common=len(ids(selected) & ids(old)),
                            credit=c["credit_R"],
                            empty=credit(old),
                            ranked=credit(selected),
                            weighted=credit(selected, True),
                        )
                    )
                cards.save_cards([c])
    print(a, len(rows))
    return rows


if __name__ == "__main__":
    data = pd.DataFrame(sum([run(a) for a in coins], []))
    data.to_csv(R / "flow_cards.csv", index=False)
    summary = []
    for (asset, period), g in data.groupby(["asset", "period"]):
        for method in ["empty", "ranked", "weighted"]:
            summary.append(
                dict(
                    asset=asset,
                    period=period,
                    method=method,
                    n=len(g),
                    set_changed=g.changed.mean(),
                    auc=roc_auc_score(g.credit > 0, g[method]),
                    mae_R=abs(g.credit - g[method]).mean(),
                )
            )
    pd.DataFrame(summary).to_csv(R / "flow_metrics.csv", index=False)
