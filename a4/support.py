"""Post-hoc support failure ablation. No parameter grid."""

import pickle, numpy as np, pandas as pd
from frozen_features import extend
from actions import enrich
from economy import evaluate, out
from locked import plans

with open("cache/a4/streams.pkl", "rb") as fp:
    book, P, f = pickle.load(fp)
d = extend("ETH", pd.read_pickle("cache/a3/ETH.pkl"))
enrich(d)
valid = (d.support >= 0).to_numpy()[-len(f["ETH"]) :]
rows = []
orders = []
daily = {}
for label, delay, bp in [("normal", 1, 5), ("hard", 5, 10), ("severe", 15, 20)]:

    def apply(asset, key):
        mask = np.zeros(len(f[asset]), bool)
        mask[[p.s // 60 - 1 for p in book[key]]] = True
        return plans(
            {"ETH": "E1", "SOL": "S3", "BTC": "B2"}[asset], mask, f, P, delay, bp
        )

    for key in ["E1", "E_joint"]:
        orig = apply("ETH", key)
        keep = [p for p in orig if valid[p.s // 60 - 1]]
        for kind, ps in [("raw", orig), ("intact", keep)]:
            for combo in [False, True]:
                tag = f'{label}_{key}_{kind}_{"pool" if combo else "solo"}'
                seq = [(p, 0.5 if combo else 1, 0, key) for p in ps]
                if combo:
                    seq.extend((p, 0.5, 0, "B_joint") for p in apply("BTC", "B_joint"))
                    seq.extend((p, 0.5, 0, "S3") for p in apply("SOL", "S3"))
                    seq.sort(key=lambda r: r[0].s)
                r, g, v = evaluate(tag, seq, P)
                rows.extend(r)
                orders.append(g)
                daily[tag] = v
pd.DataFrame(rows).to_csv(out / "support.csv", index=False)
pd.concat(orders).to_csv(
    out / "support_orders.csv.gz",
    index=False,
    compression={"method": "gzip", "mtime": 0},
)
pd.DataFrame(daily, index=pd.date_range("2024", periods=len(v), freq="D")).to_csv(
    out / "support_daily.csv"
)
