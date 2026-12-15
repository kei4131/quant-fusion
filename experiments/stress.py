"""Sensitivity of the three selected candidates to execution assumptions."""

import sys

sys.path.insert(0, "src")
import numpy as np
import pandas as pd
from engine import load

details = pd.read_csv("results/candidates.csv", parse_dates=["entry", "end"])
rows = []
for asset, g in details.groupby("asset"):
    d = load(asset).set_index("t").loc["2024":]
    start = d.o.iloc[0]
    r = g.net.to_numpy()
    base = dict(
        asset=asset,
        buy_hold=d.c.iloc[-1] / start * 0.9988 / 1.0012 - 1,
        hold_dd=(d.c / d.c.cummax() - 1).min(),
    )
    # Keep original exit schedule and block competing orders as in the initial replay.
    delayed = d.o.loc[g.entry + pd.Timedelta(hours=1)].to_numpy()
    base["late_market"] = np.prod(g.exit.to_numpy() / delayed * 0.9988 / 1.0012) - 1
    rng = np.random.default_rng(4131)
    misses = np.prod(1 + r * (rng.random((5000, len(r))) > 0.25), axis=1) - 1
    base["miss25_p05"], base["miss25_p50"] = np.quantile(misses, [0.05, 0.50])
    if asset != "BTC":
        low = d.l.loc[g.entry].to_numpy()
        for bp in (5, 10, 20):
            fill = low < g.price.to_numpy() * (1 - bp / 10000)
            base[f"fill_{bp}"] = fill.sum()
            base[f"penetration_{bp}"] = np.prod(1 + r[fill]) - 1
    rows.append(base)
pd.DataFrame(rows).to_csv("results/stress.csv", index=False, float_format="%.10g")
