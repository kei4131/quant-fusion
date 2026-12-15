"""Descriptive benchmark and block resampling. No selection correction."""

import pandas as pd, numpy as np
from ledger import out

data = pd.read_csv(out / "portfolio_daily.csv.gz", index_col=0, parse_dates=True)
stats = pd.read_csv(out / "portfolio.csv").set_index("name")
hold = []
for a in ["ETH", "BTC", "SOL"]:
    prices = np.load("cache/" + a + ".npy")
    hold.append(prices[1439::1440, 3] / prices[0, 0] * 0.9988 / 1.0012)
hold = np.mean(hold, axis=0)
data["hold"] = hold
print("buy hold", hold[-1] - 1)
monthly = np.log(data.resample("ME").last()).diff()
monthly.iloc[0] = np.log(data.iloc[30])
rng = np.random.default_rng(4131)
idx = (rng.integers(24, size=(5000, 8, 1)) + np.arange(3)) % 24
records = []
for sc in ["normal", "hard", "severe"]:
    for group, rule in [("core", "half"), ("rapid", "fixed"), ("experts", "half")]:
        name = f"{group}_{sc}_{rule}_listed"
        a1 = f"A1_{sc}_{rule}_listed"

        def resample(k):
            return np.expm1(monthly[k].to_numpy()[idx].sum((1, 2)))

        pnl = resample(name)
        diff = pnl - resample(a1)
        usage = stats.loc[name, "usage"]
        records.append(
            dict(
                name=name,
                months_up=(monthly[name] > 0).sum(),
                worst_month=np.expm1(monthly[name].min()),
                hold=hold[-1] - 1,
                hold_initial_weight=usage * (hold[-1] - 1),
                p05=np.quantile(pnl, 0.05),
                p95=np.quantile(pnl, 0.95),
                behind_a1=np.mean(diff < 0),
            )
        )
pd.DataFrame(records).to_csv(out / "context.csv", index=False)
