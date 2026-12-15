import pandas as pd, numpy as np
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import hashlib, time, zipfile, io
from urllib.request import urlopen

folder = Path("cache/a4/early")
folder.mkdir(parents=True, exist_ok=True)


def fetch(path):
    dest = folder / Path(path).name
    for i in range(4):
        try:
            if not dest.exists():
                raw = urlopen(
                    "https://data.binance.vision/data/" + path, timeout=35
                ).read()
                assert zipfile.is_zipfile(io.BytesIO(raw))
                dest.write_bytes(raw)
            return hashlib.sha256(dest.read_bytes()).hexdigest() + "  " + path
        except Exception:
            if i == 3:
                raise
            time.sleep(i + 1)


paths = [
    f"spot/monthly/klines/{a}USDT/1m/{a}USDT-1m-{y}-{m:02d}.zip"
    for a in ["BTC", "ETH"]
    for y in range(2021, 2024)
    for m in range(1, 13)
]
with ThreadPoolExecutor(6) as p:
    hashes = list(p.map(fetch, paths))
Path("a4/results/early.sha256").write_text("\n".join(hashes) + "\n")
for a in ["BTC", "ETH"]:
    d = pd.concat(
        [
            pd.read_csv(
                "cache/a4/early/" + s.split("/")[-1], header=None, usecols=range(5)
            )
            for s in paths
            if a in s
        ]
    )
    d.index = pd.to_datetime(d.pop(0), unit="ms")
    assert d.index.is_unique and d.index.is_monotonic_increasing
    x = d.reindex(pd.date_range("2021", "2024", freq="min", inclusive="left"))
    print(a, len(x), x.isna().any(axis=1).sum())
    np.save("cache/a4/" + a, x.to_numpy(float))
