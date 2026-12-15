from frozen_features import extend
import pandas as pd, numpy as np


def load_data():
    d = {}
    P = {}
    for a in ["BTC", "ETH", "SOL"]:
        d[a] = extend(a, pd.read_pickle("cache/a3/" + a + ".pkl"))
        P[a] = np.vstack([np.load(k + a + ".npy") for k in ["cache/", "cache/a3/"]])
        t = d[a].t[d[a].t >= "2024"]
        assert (
            t.max() == pd.Timestamp("2026-12-15 02:00")
            and len(P[a]) == 60 * len(t) == 1553940
        )
        assert np.all(t.diff().dropna() == pd.Timedelta(hours=1))
    return d, P
