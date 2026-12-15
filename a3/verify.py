import numpy as np, pandas as pd, hashlib, json
from pathlib import Path

root = Path("a3/results")
for row in pd.read_csv(root / "data.csv").itertuples():
    assert (
        hashlib.sha256((Path("cache/a3") / row.file).read_bytes()).hexdigest()
        == row.sha256
    )
for row in pd.read_csv(root / "liquidity.csv").drop_duplicates("file").itertuples():
    assert (
        hashlib.sha256((Path("cache/a3/ticks") / row.file).read_bytes()).hexdigest()
        == row.sha256
    )
for period in ["history", "evaluation"]:
    m = pd.read_csv(root / (period + "_metrics.csv")).set_index("name")
    daily = pd.read_csv(root / (period + "_daily.csv"), index_col=0)
    monthly = pd.read_csv(root / (period + "_monthly.csv"), index_col=0)
    book = pd.read_csv(root / (period + "_orders.csv.gz"))
    mark = pd.read_csv(root / (period + "_attribution.csv")).groupby("model").pnl.sum()
    assert np.allclose((1 + monthly).prod(), daily.iloc[-1])
    for static in ["True", "False"]:
        cards = pd.read_csv(root / (period + "_cards_" + static + ".csv"))
        for k in ["safe", "decay"]:
            latest = cards[k + "_latest"].dropna()
            assert (latest + 27 < cards.full_index[latest.index]).all()
            if static == "True":
                assert latest.max() + 27 < cards.full_index.iloc[0]
    T = int(m.days.iloc[0] * 1440)
    for name, g in book.groupby("model"):
        cash = np.zeros(T + 1)
        np.add.at(cash, g.s, -g.capital)
        np.add.at(cash, g.end, g.capital + g.pnl)
        balance = 1 + cash.cumsum()
        assert balance.min() > -1e-9
        assert (
            np.isclose(balance[-1], 1 + m.loc[name, "r12"])
            and np.isclose(balance[-1], daily[name].iloc[-1])
            and np.isclose(mark[name], balance[-1] - 1)
        )
        for _, q in g.groupby("a"):
            assert np.all(q.s.values[1:] >= q.end.values[:-1])
        f = g[g.j >= 0]
        assert ((f.j >= f.post) & (f.j < f.end)).all()
        assert np.allclose(f.sell / f.p * 0.9988 / 1.0012 - 1, f.net)
        assert np.allclose(f.net * f.capital, f.pnl)
    for scenario in ["normal", "hard", "severe"]:
        assert np.allclose(
            daily["F1_" + scenario],
            daily[[k + "_" + scenario for k in ("E2", "B2", "S4")]].mean(axis=1),
        )
        assert np.allclose(
            daily["F2fixed_" + scenario],
            daily[[k + "_" + scenario for k in ("E1", "B2", "S3")]].mean(axis=1),
        )
    print(period, len(m), len(book), T, "OK")
