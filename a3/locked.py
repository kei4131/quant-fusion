import numpy as np, pandas as pd, json, heapq
from pathlib import Path
from dataclasses import dataclass
from frozen_features import extend
from frozen_cards import cards
from scipy.optimize import brentq

config = json.load(open("a2/freeze.json"))
scenarios = dict(
    zip(
        ["normal", "hard", "severe"],
        config["execution_delay_minutes_and_extra_penetration_bp"],
    )
)
groups = {
    f"F{j}": (p["priority"], p["rule"])
    for j, p in enumerate(config["portfolios"].values(), 1)
}
groups.update(
    F2fixed=(["E1", "B2", "S3"], "fixed"),
    A1=(["E1", "B1", "S1"], "half"),
    A0=(["E0", "B0", "S0"], "fixed"),
)
extra = dict(
    E0=(0.5, 3, 24, "time"),
    B0=(0, 1, 12, "confirm"),
    S0=(0.5, 3, 24, "time"),
    B1=(0.5, 3, 24, "time"),
    S1=(0.5, 3, 24, "time"),
    ED=(0.35, 3, 24, "dynamic"),
    EF=(0.5, 3, 24, "fallback"),
)
out = Path("a3/results")


def params(k):
    if k in extra:
        return extra[k]
    p = config["strategies"][k]
    return tuple(p[j] for j in ["depth", "wait", "hold", "exit"])


def load(period):
    old = period == "history"
    data = {}
    prices = {}
    lib = {}
    for a in ["ETH", "BTC", "SOL"]:
        folder = Path("cache") if old else Path("cache/a3")
        prices[a] = np.load(folder / (a + ".npy"))
        d = extend(a, None if old else pd.read_pickle(folder / (a + ".pkl")))
        first = len(d) - len(prices[a]) // 60
        f = d.iloc[first:].reset_index(drop=True)
        assert f.t.iloc[0] == pd.Timestamp("2024" if old else "2026")
        assert f.t.diff().dropna().eq(pd.Timedelta(hours=1)).all()
        data[a] = f
        if a == "SOL":
            for static in [False, True]:
                lib[static] = cards(d, first, static)
                lib[static]["full_index"] = np.arange(first, len(d))
                lib[static].to_csv(out / f"{period}_cards_{static}.csv", index=False)
    assert len(set(len(p) for p in prices.values())) == 1
    return data, prices, lib


def signals(data, lib):
    e, b, s = [data[k] for k in ["ETH", "BTC", "SOL"]]
    common = (e.trend > 2) & (e.prob > 0.52)
    union = common & (e.zone | e.confluence)
    flush = s.zone & (s.wick > 0.5)
    base = (b.trend < -2) & (b.lag24 > 1.5)
    return dict(
        E1=union,
        E2=union & (e.accel <= 0),
        E7=(e.risk > 0.3) & (e.m6 < -2) & (e.wick > 0),
        B2=base,
        S3=flush & (lib.safe > 0),
        S4=flush & (lib.safe > 0) & (lib.decay > 0.52),
        E0=common & e.zone,
        B0=b.zone & (b.prob > 0.52) & (b.lagfactor > 1.06936429),
        S0=s.zone & (s.trend > 2) & (s.memory > 0.52),
        B1=base,
        S1=flush & (lib.decay > 0.52),
        ED=union,
        EF=common & e.zone & e.confluence,
    )


@dataclass
class Plan:
    key: str
    a: str
    s: int
    post: int
    limit: float
    expire: int
    j: int
    p: float
    end: int
    sell: float
    status: str


def plans(key, mask, data, prices, delay, bp, legacy=False):
    a = {"E": "ETH", "B": "BTC", "S": "SOL"}[key[0]]
    f = data[a]
    o, h, l, c = prices[a].T
    T = len(o)
    dep, wait, hold, mode = params(key)
    result = []
    for i in np.flatnonzero(mask & (f.usable if legacy else f.valid)):
        s = (i + 1) * 60
        if s >= T:
            continue
        if legacy and s + (wait + hold) * 60 > T:
            continue
        ref = f.c.iat[i]
        atr = f.atr.iat[i]
        limit = ref - dep * atr
        expire = s + wait * 60
        b = s + delay
        j = -1
        p = limit
        if mode == "confirm":
            if expire + delay < T and c[expire - 1] > ref:
                j = expire + delay
                p = o[j]
        else:
            for pos in range(b, min(expire, T), 30 if mode == "dynamic" else wait * 60):
                if mode == "dynamic":
                    p = min(ref, c[pos - 1]) - dep * atr
                touched = l[
                    pos : min(T, expire, pos + 30 if mode == "dynamic" else expire)
                ] < p * (1 - bp / 1e4)
                if touched.any():
                    j = pos + int(touched.argmax())
                    break
            if j < 0 and mode == "fallback" and expire < T:
                j = expire
                p = o[j]
        if j < 0:
            end = min(expire, T)
            sell = 0.0
            status = "expired" if expire <= T else "pending"
        else:
            duration = (
                12
                if mode in ["vol", "dynamic", "fallback"] and f.risk.iat[i] > 0.15
                else hold
            )
            due = (j // 60 + duration) * 60
            end = min(T, due)
            sell = c[end - 1]
            status = "closed" if due <= T else "marked"
        result.append(Plan(key, a, s, b, limit, expire, j, p, end, sell, status))
    return result


def arrange(pool, keys):
    return sorted([p for k in keys for p in pool[k]], key=lambda p: p.s)


def account(stream, rule, prices, bp=12, detail=False):
    T = len(prices["BTC"])
    fee = bp / 1e4
    free = dict.fromkeys(prices, 1 / 3) if rule == "fixed" else {"cash": 1.0}
    lock = dict.fromkeys(prices, 0)
    queue = []
    book = []
    blocked = []
    if detail:
        pnl = np.zeros(T)
        held = np.zeros(T)
        cost = np.zeros(T)
        pending = np.zeros(T)
    for p in stream:
        a = p.a
        s = p.s
        if lock[a] > s:
            if detail:
                blocked.append([p.key, s, "busy"])
            continue
        while queue and queue[0][0] <= s:
            _, k, val, q = heapq.heappop(queue)
            free[k] += val
        k = a if rule == "fixed" else "cash"
        basis = sum(free.values()) + sum(z[3] for z in queue)
        q = min(free[k], basis * (0.5 if rule == "half" else 1))
        if q < 1e-10:
            if detail:
                blocked.append([p.key, s, "cash"])
            continue
        free[k] -= q
        lock[a] = p.end
        r = 0 if p.j < 0 else p.sell / p.p * (1 - fee) / (1 + fee) - 1
        heapq.heappush(queue, (p.end, k, q * (1 + r), q))
        if detail:
            pending[s : p.end if p.j < 0 else p.j] += q
            if p.j >= 0:
                j = p.j
                e = p.end
                held[j : e - 1] += q * prices[a][j : e - 1, 3] / p.p / (1 + fee)
                cost[j : e - 1] += q
                pnl[e - 1] += q * r
            book.append(dict(**vars(p), capital=q, net=r, pnl=q * r))
    final = sum(free.values()) + sum(x[2] for x in queue)
    if not detail:
        return final - 1
    nav = 1 + np.cumsum(pnl) + held - cost
    assert (nav - held - pending).min() > -1e-8 and abs(nav[-1] - final) < 1e-8
    return pd.DataFrame(book), nav, held / nav, pending / nav, blocked


def stats(stream, rule, prices):
    book, nav, held, pending, blocked = account(stream, rule, prices, 12, True)
    T = len(nav)

    def total(b):
        return account(stream, rule, prices, b)

    fills = book[book.j >= 0] if len(book) else book
    r = fills.net.to_numpy() if len(fills) else np.array([])
    gain = fills.pnl if len(fills) else pd.Series(dtype=float)
    row = dict(
        signals=len(stream),
        orders=len(book),
        n=len(fills),
        fill=len(fills) / max(len(book), 1),
        days=T / 1440,
        dd=(nav / np.maximum.accumulate(np.maximum(nav, 1)) - 1).min(),
        usage=held.mean(),
        reserve=pending.mean(),
        blocked_cash=sum(x[2] == "cash" for x in blocked),
        annual=nav[-1] ** (365 * 1440 / T) - 1,
        **{f"r{b}": total(b) for b in (0, 5, 12, 20)},
    )
    if len(r):
        row.update(
            be=brentq(total, -2000, 2000),
            win=(r > 0).mean(),
            worst=r.min(),
            avg=r.mean(),
            payoff=(
                r[r > 0].mean() / -r[r < 0].mean()
                if (r < 0).any() and (r > 0).any()
                else None
            ),
            hours=(fills.end - fills.j).mean() / 60,
            top3_positive_share=(
                gain[gain > 0].nlargest(3).sum() / gain[gain > 0].sum()
                if (gain > 0).any()
                else None
            ),
        )
    return row, book, nav, held, pending, blocked
