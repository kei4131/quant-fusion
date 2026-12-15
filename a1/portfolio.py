from replay import *
import heapq

M = {a: Market(a) for a in ["ETH", "BTC", "SOL"]}
cards = pd.read_csv("../quant-ai/a1/results/cards.csv").set_index("idx")


def signals(group):
    book = []
    hard = group.endswith("Hard")
    group = group.removesuffix("Hard")
    for a, m in M.items():
        f = m.f
        opts = dict(bp=5, delay=1)
        if a == "ETH":
            mask = (f.trend > 2) & (f.prob > 0.52)
            if group == "dynamic":
                mask &= f.zone | f.confluence
                opts.update(mode="dynamic", exit="vol")
            elif group == "shallow":
                mask &= f.zone | f.confluence
                opts.update(depth=0.35, exit="vol")
            elif group == "fallback":
                mask &= f.zone & f.confluence
                opts.update(mode="fallback", exit="vol")
            else:
                mask &= f.zone
        elif a == "BTC":
            if group in ["dynamic", "fallback", "shallow"]:
                mask = (f.trend < -2) & (f.lag24 > 1.5)
            else:
                mask = f.zone & (f.prob > 0.52) & (f.lagfactor > 1.06936429)
                opts = dict(mode="confirm", hold=12, delay=1)
        else:
            if group in ["dynamic", "fallback", "shallow"]:
                decay = cards.decay.reindex(m.full.index).to_numpy()[-len(f) :]
                mask = f.zone & (f.wick > 0.5) & (decay > 0.52)
            else:
                mask = (f.trend > 2) & f.zone & (f.memory > 0.52)
        if hard:
            opts.update(bp=10, delay=5)
        if group == "A0":
            opts.update(bp=0, delay=0)
        m.run(group, mask, **opts, save=True, intents=True)
        for s, e, fills, sell, _ in m.books[group]:
            book.append((s, a, e, fills, sell))
    return book


def simulate(book, policy, b, priority, record=False):
    free = dict.fromkeys(M, 1 / 3) if policy == "fixed" else {"pool": 1.0}
    active = []
    lock = dict.fromkeys(M, 0)
    trades = denied = attempts = 0
    if record:
        balance = np.zeros(T)
        held = np.zeros(T)
        reserved = np.zeros(T)
    ledger = []
    fee = b / 10000
    for s, a, e, fills, sell in sorted(
        book, key=lambda v: (v[0], priority.index(v[1]))
    ):
        if s < lock[a]:
            continue
        while active and active[0][0] <= s:
            end, key, value, principal = heapq.heappop(active)
            free[key] += value
        key = a if policy == "fixed" else "pool"
        total = sum(free.values()) + sum(z[3] for z in active)
        fraction = {
            "fixed": 1.0,
            "half": 0.5,
            "full": 1.0,
            "risk": 0.6 if M[a].arr["risk"][s // 60 - 1] <= 0 else 0.3,
        }[policy]
        amount = min(free[key], fraction * total)
        if amount < 1e-9:
            denied += 1
            continue
        lock[a] = e
        free[key] -= amount
        assert min(free.values()) >= -1e-10
        attempts += 1
        value = amount
        j = e
        if fills:
            assert len(fills) == 1
            trades += 1
            j, px, w = fills[0]
            assert w == 1
            value = amount * sell / px * (1 - fee) / (1 + fee)
            if record:
                mark = amount * M[a].c[j:e] / px / (1 + fee)
                balance[j : e - 1] += mark[:-1] - amount
                held[j:e] += mark
        if record:
            reserved[s:j] += amount
            ledger.append([s, e, a, amount, j if fills else None, value - amount])
        heapq.heappush(active, (e, key, value, amount))
    wealth = sum(free.values()) + sum(z[2] for z in active)
    if not record:
        return wealth - 1
    delta = np.zeros(T)
    for s, e, a, amount, j, pnl in ledger:
        delta[e - 1] += pnl
    nav = 1 + np.cumsum(delta) + balance
    assert abs(nav[-1] - wealth) < 1e-8
    row = dict(
        n=trades,
        attempts=attempts,
        denied=denied,
        exposure=(held / nav).mean(),
        reserved=(reserved / nav).mean(),
        dd=(nav / np.maximum.accumulate(np.maximum(nav, 1)) - 1).min(),
        yr24=nav[366 * 1440 - 1] - 1,
        yr25=wealth / nav[366 * 1440 - 1] - 1,
    )
    return row, nav[1439::1440], ledger


rows = []
daily = {}
logs = []
for group in [
    "A0",
    "matched",
    "dynamic",
    "fallback",
    "shallow",
    "matchedHard",
    "dynamicHard",
    "fallbackHard",
    "shallowHard",
]:
    book = signals(group)
    for policy in ["fixed", "half", "risk", "full"]:
        for priority in (["EBS"] if policy == "fixed" else ["EBS", "SBE"]):
            key = group + "_" + policy + "_" + priority
            order = [{"E": "ETH", "B": "BTC", "S": "SOL"}[i] for i in priority]
            stats, daily[key], ledger = simulate(book, policy, 12, order, True)
            logs.extend([[key, *z] for z in ledger])
            costs = {f"r{b}": simulate(book, policy, b, order) for b in [0, 5, 12, 20]}
            be = brentq(lambda b: simulate(book, policy, b, order), -100, 150)
            rows.append(dict(name=key, **stats, **costs, be=be))
pd.DataFrame(rows).to_csv(out / "portfolio.csv", index=False)
pd.DataFrame(daily, index=pd.date_range("2024-01-01", "2025-12-31")).to_csv(
    out / "daily.csv"
)
pd.DataFrame(logs, columns="name start end asset capital fill pnl".split()).to_csv(
    out / "capital.csv.gz", index=False, compression={"method": "gzip", "mtime": 0}
)
