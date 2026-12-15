import pandas as pd
import numpy as np
from pathlib import Path

root = Path("results")
daily = pd.read_csv(root / "daily.csv")
checks = pd.read_csv(root / "checks.csv").set_index("asset")
assert len(pd.read_csv(root / "grid.csv")) == 2376
assert len(pd.read_csv(root / "local.csv")) == 171
assert len(pd.read_csv(root / "conversion.csv")) == 30
for a, g in pd.read_csv(root / "candidates.csv").groupby("asset"):
    assert (g.signal < g.entry).all() and (g.entry <= g.end).all()
    assert (g.entry.iloc[1:].values > g.end.iloc[:-1].values).all()
    assert len(g) == checks.loc[a, "n"]
    for bp in [0, 5, 12, 20]:
        nav = (g.exit / g.price * (10000 - bp) / (10000 + bp)).prod()
        assert np.isclose(nav - 1, checks.loc[a, f"return_{bp}"])
    assert np.isclose((1 + g.net).prod(), daily[a].iloc[-1])
assert np.allclose(daily[["BTC", "ETH", "SOL"]].mean(axis=1), daily.portfolio)
