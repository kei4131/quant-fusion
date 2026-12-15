from pathlib import Path
import pandas as pd, numpy as np
from sklearn.metrics import roc_auc_score

out = Path("a3/results")
names = ["E1", "E2", "E7", "B2", "S3", "S4"]
rows = []
regimes = []
prob = []
basis = []
for phase in ["history", "evaluation"]:
    metrics = pd.read_csv(out / f"{phase}_metrics.csv").set_index("name")
    signals = pd.read_csv(out / f"{phase}_signals.csv.gz")
    orders = pd.read_csv(out / f"{phase}_orders.csv.gz")
    folder = Path("cache" if phase == "history" else "cache/a3")
    for a in ["ETH", "BTC", "SOL"]:
        m = np.load(folder / (a + ".npy"))
        c = m[:, 3]
        o = m[:, 0]
        d = pd.read_csv(out / f"{phase}_{a}_state.csv.gz")
        regimes.append(
            dict(
                phase=phase,
                asset=a,
                n=len(d),
                up=(d.trend > 2).mean(),
                down=(d.trend < -2).mean(),
                flat=(d.trend.abs() <= 2).mean(),
                expansion=(d.risk > 0.15).mean(),
                support=d.zone.mean(),
                hold=c[-1] / o[0] * 0.9988 / 1.0012 - 1,
            )
        )
        if a == "ETH":
            z = d.zone.to_numpy()
            ix = np.flatnonzero(z[:-12])
            truth = (c[(ix + 13) * 60 - 1] > o[(ix + 1) * 60]).astype(int)
            prob.append(
                dict(
                    phase=phase,
                    n=len(ix),
                    auc=roc_auc_score(truth, d.prob[ix]),
                    brier=np.mean((truth - d.prob[ix]) ** 2),
                    base=truth.mean(),
                )
            )
        for key in [k for k in names if k[0] == a[0]]:
            sig = signals[signals.key == key]
            g = orders[orders.model == key + "_normal"]
            fills = g[g.j >= 0]
            r = metrics.loc[key + "_normal"]
            gross = fills.sell / fills.p - 1
            missed = g[g.j < 0]
            ix = missed.s.to_numpy()
            ix = ix[ix + 1440 <= len(c)]
            minute = fills.j.to_numpy()
            early = minute[minute + 60 <= len(c)]
            price = fills.loc[fills.j.isin(early), "p"].to_numpy()
            rows.append(
                dict(
                    phase=phase,
                    expert=key,
                    signals=len(sig),
                    signals_per30=len(sig) * 30 / r.days,
                    fills_per30=r.n * 30 / r.days,
                    recovery24_bp=sig.recovery24.mean() * 1e4,
                    positive24=(sig.recovery24.dropna() > 0).mean(),
                    orders=len(g),
                    fills=len(fills),
                    fill=r["fill"],
                    gross_mean_bp=gross.mean() * 1e4,
                    net_mean_bp=r.avg * 1e4,
                    win=r.win,
                    first60_bp=(c[early + 59] / price - 1).mean() * 1e4,
                    missed24_bp=(c[ix + 1439] / o[ix] - 1).mean() * 1e4,
                    wait_minutes=(fills.j - fills.s).mean(),
                    worst=r.worst,
                )
            )
    daily = pd.read_csv(out / f"{phase}_daily.csv", index_col=0, parse_dates=True)
    for k in [
        "cash",
        "buy_hold",
        "matched_F1_normal",
        "matched_F2_normal",
        "matched_F3_normal",
        "F2fixed_normal",
        "F2_normal",
    ]:
        y = daily[k]
        basis.append(
            dict(
                phase=phase,
                name=k,
                return_net=y.iloc[-1] - 1,
                daily_dd=(y / y.cummax().clip(lower=1) - 1).min(),
            )
        )
for file, lines in [
    ("migration", rows),
    ("regimes", regimes),
    ("probability", prob),
    ("benchmarks", basis),
]:
    pd.DataFrame(lines).to_csv(out / (file + ".csv"), index=False)
m = pd.read_csv(out / "evaluation_monthly.csv", index_col=0)
m[["F1_normal", "F2_normal", "F3_normal", "buy_hold", "matched_F2_normal"]].to_csv(
    out / "months.csv"
)
rng = np.random.default_rng(4131)
sim = []
for key in ["F1", "F2", "F3"]:
    z = np.log1p(m[key + "_normal"].to_numpy())
    for block in [1, 3]:
        idx = (
            rng.integers(len(z), size=(5000, len(z) // block, 1)) + np.arange(block)
        ) % len(z)
        a = np.expm1(z[idx].sum((1, 2)))
        sim.append(
            dict(
                key=key,
                block=block,
                p05=np.quantile(a, 0.05),
                p95=np.quantile(a, 0.95),
                fraction_positive=np.mean(a > 0),
            )
        )
pd.DataFrame(sim).to_csv(out / "dispersion.csv", index=False)
