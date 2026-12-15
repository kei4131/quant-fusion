from engine import load
from structure import prepare
from pathlib import Path
import pandas as pd
import numpy as np

for a in ["BTC", "ETH", "SOL"]:
    f = prepare(load(a), a)
    m = pd.concat(
        [
            pd.read_csv(p, header=None, usecols=range(5))
            for p in sorted(Path("cache/a1").glob(a + "USDT-1m*"))
        ],
        ignore_index=True,
    )
    m.columns = list("tohlc")
    t = pd.to_datetime(m.t.where(m.t < 1e14, m.t // 1000), unit="ms")
    assert t.equals(
        pd.Series(pd.date_range("2024-01-01", "2025-12-31 23:59", freq="min"))
    )
    data = m[list("ohlc")].to_numpy(float)
    h = data.reshape(-1, 60, 4)
    check = np.c_[h[:, 0, 0], h[:, :, 1].max(1), h[:, :, 2].min(1), h[:, -1, 3]]
    assert np.array_equal(check, f.loc[f.t >= "2024", list("ohlc")].to_numpy())
    print(
        a,
        len(t),
        np.max(abs(check - f.loc[f.t >= "2024", list("ohlc")].to_numpy())),
        flush=True,
    )
    np.save("cache/" + a, data)
    f.to_pickle("cache/" + a + ".pkl")
