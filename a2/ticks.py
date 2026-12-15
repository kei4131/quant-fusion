from pathlib import Path
from urllib.request import urlopen
import pandas as pd, numpy as np, hashlib
from concurrent.futures import ThreadPoolExecutor

root = Path("cache/a2")
root.mkdir(exist_ok=True)
base = pd.Timestamp("2024-01-01")
g = pd.read_csv("a1/results/ETH_orders.csv.gz")
g = g[g.name == "model_transfer_0.52_pull_5"]


def check(r):
    t = base + pd.Timedelta(minutes=int(r.start))
    assert t.hour <= 21
    file = f"ETHUSDT-aggTrades-{t.date()}.zip"
    path = root / file
    if not path.exists():
        path.write_bytes(
            urlopen(
                "https://data.binance.vision/data/spot/daily/aggTrades/ETHUSDT/" + file,
                timeout=45,
            ).read()
        )
    data = pd.read_csv(path, header=None, usecols=[1, 2, 5, 6])
    ts = pd.to_datetime(data[5], unit="us" if t.year == 2025 else "ms")
    assert ts.is_monotonic_increasing and ts.iloc[0].date() == t.date()
    z = data[(ts >= t + pd.Timedelta(minutes=1)) & (ts < t + pd.Timedelta(minutes=180))]
    f = pd.read_pickle("cache/ETH.pkl").query("t>='2024'").iloc[int(r.start // 60) - 1]
    p = f.c - 0.35 * f.atr
    hits = z[z[1] < p * 0.9995]
    first = (ts.loc[hits.index[0]] - t).total_seconds() if len(hits) else np.nan
    return [
        file,
        hashlib.sha256(path.read_bytes()).hexdigest(),
        r.start,
        r.fill - r.start,
        first,
        len(hits),
        z.loc[(z[1] < p) & z[6], 2].sum(),
    ]


items = []
for year in [2024, 2025]:
    for fill in [True, False]:
        items += list(
            g[
                ((g.start < 527040) == (year == 2024))
                & (g["fill"].notna() == fill)
                & ((g.start // 60) % 24 <= 21)
            ]
            .head(2)
            .itertuples()
        )
with ThreadPoolExecutor(3) as pool:
    df = pd.DataFrame(
        pool.map(check, items),
        columns="file sha256 start minute first_seconds through_count sell_volume_below".split(),
    )
df.to_csv("a2/results/ticks.csv", index=False)
