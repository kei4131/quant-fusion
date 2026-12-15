from replay import *
from language import *

groups = {
    "ETH": [
        "base_0_0",
        "base_5_1",
        "base_10_1",
        "round2_union_vol_dynamic_5_1",
        "round2_both_vol_fallback_5_1",
        "round2_multi_vol_dynamic_5_1",
        "market5",
        "model_transfer_0.52_pull_5",
        "model_transfer_0.52_pull_10",
        "model_transfer_0.52_dynamic_10",
    ],
    "BTC": [
        "A0",
        "original_5",
        "transformer_4132_union_12_5",
        "transformer_4132_solo_12_5",
        "pressure_24_1.5_5_1",
    ],
    "SOL": [
        "zone_up_frozen_0",
        "zone_up_frozen_5",
        "zone_up_decay_5",
        "long_all_decay_5",
        "flush_all_decay_5",
    ],
}
daily = {}
stats = []
for asset, names in groups.items():
    tab = pd.read_csv(out / (asset + ".csv")).set_index("name")
    orders = pd.read_csv(out / (asset + "_orders.csv.gz"))
    c = np.load("cache/" + asset + ".npy")[:, 3]
    for name in names:
        g = orders[orders.name == name].dropna(subset=["fill"])
        assert (g.start <= g["fill"]).all() and (g["fill"] < g.end).all()
        assert np.all(g.start.to_numpy()[1:] >= g.end.to_numpy()[:-1])
        bal = np.ones(T)
        last = 0
        v = 1
        for r in g.itertuples():
            j = int(r.fill)
            k = r.end
            bal[last:j] = v
            bal[j:k] = v * c[j:k] / r.price / 1.0012
            v *= r.sell / r.price * 0.9988 / 1.0012
            bal[k - 1] = v
            last = k
            assert abs(r.nav - v) < 1e-8
        bal[last:] = v
        assert abs(v - 1 - tab.loc[name, "r12"]) < 1e-8
        key = asset + "_" + name
        daily[key] = bal[1439::1440]
        stats.append(
            [
                key,
                len(g),
                bal[366 * 1440 - 1] - 1,
                v / bal[366 * 1440 - 1] - 1,
                (bal / np.maximum.accumulate(np.maximum(bal, 1)) - 1).min(),
                v - 1,
            ]
        )
    baseline = orders[(orders.name == names[0]) & orders["fill"].notna()]
    old = pd.read_csv("results/candidates.csv").query("asset==@asset")
    assert np.allclose(baseline.sell / baseline.price - 1, old["exit"] / old.price - 1)
    assert (
        pd.to_datetime(old.entry).to_numpy()
        == np.array([stamp(j).floor("h").to_datetime64() for j in baseline["fill"]])
    ).all()
index = pd.date_range("2024-01-01", "2025-12-31")
daily = pd.DataFrame(daily, index=index)
daily.to_csv(out / "candidates_daily.csv")
pd.DataFrame(stats, columns="name n yr24 yr25 minute_dd net".split()).to_csv(
    out / "candidates.csv", index=False
)
cols = [
    "ETH_round2_union_vol_dynamic_5_1",
    "BTC_pressure_24_1.5_5_1",
    "SOL_flush_all_decay_5",
]
returns = daily[cols].pct_change().fillna(0)
returns.groupby(index.year).corr().to_csv(out / "correlation.csv")
daily_port = pd.read_csv(out / "daily.csv", index_col=0)
port = pd.read_csv(out / "portfolio.csv").set_index("name")
assert np.allclose(daily[cols].mean(axis=1), daily_port.dynamic_fixed_EBS)
assert np.allclose(daily_port.A0_fixed_EBS, pd.read_csv("results/daily.csv").portfolio)
for name, g in pd.read_csv(out / "capital.csv.gz").groupby("name"):
    delta = np.zeros(T + 1)
    np.add.at(delta, g.start, -g.capital)
    np.add.at(delta, g.end, g.capital + g.pnl)
    cash = 1 + np.cumsum(delta)
    assert cash.min() > -1e-8 and abs(cash[-1] - 1 - port.loc[name, "r12"]) < 1e-8
    assert abs(cash[-1] - daily_port[name].iloc[-1]) < 1e-8
ai = pd.read_csv("../quant-ai/a1/results/elite.csv")
btc = pd.read_csv(out / "BTC.csv").set_index("name")
for r in ai[ai.chosen].itertuples():
    assert np.isclose(r.net, btc.loc[f"{r.method}_{r.seed}_solo_12_0", "r12"])
frame = pd.read_pickle("cache/BTC.pkl")
x = {k: frame[k].fillna(0).to_numpy(float) for k in leaves}
for s in ai.formula.unique():
    seq = [vocab.index(t) for t in s.split()]
    assert np.allclose(
        vm(seq, x)[:33000], vm(seq, {k: v[:33000] for k, v in x.items()})
    )
print("Reconciled A0, AI candidates, minute curves, and cash constraints.")
