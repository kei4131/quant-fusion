"""Post-evaluation diagnostics. No account data. No feedback into locked.py."""

import hashlib, time
from concurrent.futures import ThreadPoolExecutor
from urllib.request import urlopen
from pathlib import Path
import pandas as pd, numpy as np

base = pd.Timestamp("2026-01-01")
out = Path("a3/results")
folder = Path("cache/a3/ticks")
folder.mkdir(exist_ok=True)
orders = (
    pd.read_csv(out / "evaluation_orders.csv.gz").query("model=='F2_normal'").copy()
)
orders["t"] = base + pd.to_timedelta(orders.s, unit="m")
orders["quarter"] = orders.t.dt.quarter
orders["filled"] = orders.j >= 0
subset = (
    orders[
        (orders.t.dt.hour <= 20)
        & (orders.t.dt.date < pd.Timestamp("2026-12-15").date())
    ]
    .groupby(["a", "quarter", "filled"])
    .head(1)
)


def collect(r):
    name = f"{r.a}USDT-aggTrades-{r.t.date()}.zip"
    dest = folder / name
    url = (
        "https://data.binance.vision/data/spot/daily/aggTrades/" + r.a + "USDT/" + name
    )
    if not dest.exists():
        for attempt in range(3):
            try:
                dest.write_bytes(urlopen(url, timeout=50).read())
                break
            except Exception as exc:
                if attempt == 2:
                    print(name, exc, flush=True)
                    return []
                time.sleep(1)
    d = pd.read_csv(dest, header=None, usecols=[1, 2, 5, 6])
    ts = (d[5].to_numpy() - r.t.value // 1000) / 1e6
    assert np.all(np.diff(ts) >= 0)
    price = d[1].to_numpy()
    qty = d[2].to_numpy()
    stop = (r.expire - r.s) * 60
    inside = (ts >= 60) & (ts < stop)
    beyond = inside & (price < r.limit * 0.9995)
    aggressive = inside & (price <= r.limit) & d[6].to_numpy(bool)
    times = ts[beyond]
    first = times[0] if len(times) else None
    assert (len(times) > 0) == r.filled
    if first is not None:
        assert int(first // 60) == r.j - r.s
    # Consecutive print proxy: never credit more than one second across a gap.
    duration = np.minimum(1, np.diff(ts, append=ts[-1]))[beyond].sum()
    q = price * qty
    rows = []
    for delay in [1, 5, 15]:
        executed = aggressive & (ts >= 60 * delay)
        cap = q[executed].sum()
        near = q[executed & (price >= r.limit * 0.999)].sum()
        nextsec = (ts >= stop) & (ts < stop + 1)
        arrival = (
            (np.average(price[nextsec], weights=qty[nextsec]) / r.limit - 1) * 1e4
            if nextsec.any()
            else None
        )
        for amount in (1000, 10000, 100000):
            rows.append(
                dict(
                    file=name,
                    sha256=hashlib.sha256(dest.read_bytes()).hexdigest(),
                    asset=r.a,
                    signal=r.s,
                    quarter=r.quarter,
                    fill=r.filled,
                    delay=delay,
                    amount=amount,
                    first_seconds=first,
                    seconds_with_print=len(np.unique(times.astype(int))),
                    duration_capped=duration,
                    sell_notional=cap,
                    near_10bp=near,
                    proxy_01pct=min(1, 0.001 * cap / amount),
                    proxy_1pct=min(1, 0.01 * cap / amount),
                    expiry_vwap_bp=arrival,
                    low_bp=(price[inside].min() / r.limit - 1) * 1e4,
                )
            )
    return rows


with ThreadPoolExecutor(3) as pool:
    rows = sum(pool.map(collect, subset.itertuples()), [])
pd.DataFrame(rows).to_csv(out / "liquidity.csv", index=False)
print(len(subset), len(rows))
