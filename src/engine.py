import numpy as np
import pandas as pd
from pathlib import Path


def load(a):
    paths = sorted(Path("cache").glob(a + "USDT-1h-*.zip"))
    assert len(paths) == 60
    d = pd.concat(
        [pd.read_csv(p, header=None, usecols=range(6)) for p in paths],
        ignore_index=True,
    )
    d.columns = list("tohlcv")
    d.t = pd.to_datetime(d.t.where(d.t < 1e14, d.t // 1000), unit="ms")
    assert d.t.is_monotonic_increasing and d.t.is_unique and (d.l > 0).all()
    assert (d.h >= d[["o", "c"]].max(axis=1)).all() and (
        d.l <= d[["o", "c"]].min(axis=1)
    ).all()
    return d


def execute(
    d, atr, ids, mode="open", hold=12, bracket=False, depth=0.5, wait=3, barrier=None
):
    o, h, l, c = [d[k].to_numpy() for k in "ohlc"]
    last = -1
    orders = 0
    trades = []
    for i in ids:
        if i < last:
            continue
        orders += 1
        j = i + 1
        price = o[j]
        if mode == "pull":
            price = c[i] - depth * atr[i]
            # Require penetration. Do not assume price improvement on gaps.
            while j <= i + wait and l[j] >= price:
                j += 1
            if j > i + wait:
                last = i + wait
                continue
        elif mode == "confirm":
            if c[j] <= c[i]:
                last = j
                continue
            j += 1
            price = o[j]
        end = j + hold - 1
        exitprice = c[end]
        reason = "time"
        if bracket:
            stop = price - (barrier or 1.5) * atr[i]
            target = price + (barrier or 3) * atr[i]
            for k in range(j, end + 1):
                if l[k] <= stop:
                    end = k
                    exitprice = min(stop, o[k])
                    reason = "stop"
                    break
                if h[k] >= target and (k > j or mode != "pull"):
                    end = k
                    exitprice = target
                    reason = "target"
                    break
        trades.append((i, j, end, price, exitprice, reason))
        last = end
    return orders, trades


def stats(d, orders, trades, hours):
    if not trades:
        return dict(orders=orders, n=0)
    r = np.array([b / a - 1 for i, j, k, a, b, _ in trades])

    def net(bp):
        return (1 + r) * (1 - bp / 1e4) / (1 + bp / 1e4) - 1

    c = d.c.to_numpy()
    marks = []
    equity = 1
    for i, j, k, a, b, _ in trades:
        marks.extend(equity * c[j:k] / a / 1.0012)
        equity *= b / a * 0.9988 / 1.0012
        marks.append(equity)
    eq = np.r_[1, marks]
    return dict(
        orders=orders,
        n=len(r),
        gross_bp=r.mean() * 1e4,
        win=(net(12) > 0).mean(),
        net_bp=net(12).mean() * 1e4,
        be_side_bp=1e4 * np.tanh(np.log1p(r).mean() / 2),
        exposure=len(marks) / hours,
        dd=(eq / np.maximum.accumulate(eq) - 1).min(),
        worst=net(12).min(),
        **{f"return_{bp}": np.prod(1 + net(bp)) - 1 for bp in (0, 5, 12, 20)},
    )
