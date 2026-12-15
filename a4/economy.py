"""One budget per live order. Carry all active positions across quarters."""

import numpy as np, pandas as pd, heapq
from scipy.optimize import brentq
from pathlib import Path

out = Path("a4/results")
T = 1553940


def run(stream, fee=12, fixed=False, detail=False):
    free = {a: 1 / 3 for a in ["BTC", "ETH", "SOL"]} if fixed else {"pool": 1.0}
    busy = {}
    queue = []
    ledger = []
    blocks = 0
    mult = (1 - fee / 10000) / (1 + fee / 10000)
    if detail:
        profit, held, cost, reserve = np.zeros((4, T))
    for p, cap, score, key in stream:
        if busy.get(p.a, -1) > p.s:
            continue
        while queue and queue[0][0] <= p.s:
            _, k, val, basis = heapq.heappop(queue)
            free[k] += val
        k = p.a if fixed else "pool"
        q = min(free[k], cap * (sum(free.values()) + sum(item[3] for item in queue)))
        if q <= 1e-10:
            blocks += 1
            continue
        free[k] -= q
        busy[p.a] = p.end
        r = p.sell / p.p * mult - 1 if p.j >= 0 else 0.0
        heapq.heappush(queue, (p.end, k, q * (1 + r), q))
        if detail:
            reserve[p.s : p.end if p.j < 0 else p.j] += q
            if p.j >= 0:
                a, b = p.j, p.end - 1
                held[a:b] += q * detail[p.a][a:b, 3] / (p.p * (1 + fee / 10000))
                cost[a:b] += q
                profit[b] += q * r
            ledger.append(
                dict(
                    **vars(p),
                    expert=key,
                    cap=cap,
                    score=score,
                    budget=q,
                    net=r,
                    pnl=q * r
                )
            )
    final = sum(free.values()) + sum(item[2] for item in queue)
    if not detail:
        return final - 1
    nav = 1 + profit.cumsum() + held - cost
    assert abs(nav[-1] - final) < 1e-7 and (nav - held - reserve).min() > -1e-8
    return pd.DataFrame(ledger), nav, held / nav, reserve / nav, blocks


def minute(t):
    return int((t - pd.Timestamp("2024")).total_seconds() / 60)


ends = [minute(t) for t in pd.date_range("2024", "2027", freq="QS")][:-1] + [T]
spans = (
    [("all", 0, T)]
    + [
        (str(2024 + i // 4) + "Q" + str(i % 4 + 1), a, b)
        for i, (a, b) in enumerate(zip(ends, ends[1:]))
    ]
    + [(str(2024 + i), ends[4 * i], ends[4 * i + 4]) for i in range(3)]
)


def evaluate(name, stream, P, fixed=False):
    g, v, u, w, blocks = run(stream, fixed=fixed, detail=P)
    fees = {12: v}
    for fee in [0, 5, 20]:
        fees[fee] = run(stream, fee, fixed, P)[1]

    def fn(b):
        return run(stream, b, fixed)

    be = brentq(fn, -1000, 1000) if len(g) and (g.j >= 0).any() else np.nan
    records = []
    t = np.array([p.s for p, *_ in stream])
    for period, a, b in spans:
        prev = v[a - 1] if a else 1.0
        curve = v[a:b]
        z = g[(g.j >= a) & (g.j < b)] if len(g) else g
        n = len(z)
        orders = ((g.s >= a) & (g.s < b)).sum() if len(g) else 0
        pos = z.pnl[z.pnl > 0] if n else pd.Series(dtype=float)
        ng = ((t >= a) & (t < b)).sum()
        row = dict(
            model=name,
            period=period,
            signals=ng,
            per30=ng * 43200 / (b - a),
            orders=orders,
            n=n,
            fill=n / orders if orders else 0,
            dd=(curve / np.maximum.accumulate(np.maximum(curve, prev)) - 1).min(),
            usage=u[a:b].mean(),
            pending=w[a:b].mean(),
            win=(z.net > 0).mean() if n else None,
            avg_bp=z.net.mean() * 1e4 if n else None,
            worst=z.net.min() if n else None,
            top3=pos.nlargest(3).sum() / pos.sum() if len(pos) else None,
            be=be if period == "all" else None,
            cash_blocks=blocks if period == "all" else None,
        )
        for fee, nav in fees.items():
            row["r" + str(fee)] = nav[b - 1] / (nav[a - 1] if a else 1) - 1
        records.append(row)
    daily = v[np.unique(np.r_[1439:T:1440, T - 1])]
    return records, g.assign(model=name), daily
