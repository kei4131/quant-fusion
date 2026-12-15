from candidates import *
from collections import defaultdict
import heapq

sets = dict(
    A1=["E1", "B1", "S1"],
    core=["E1", "B2", "S3"],
    rapid=["E2", "B2", "S4"],
    select=["E3", "B2", "S4"],
    light=["E4", "B8", "S4"],
    split=["E5", "B3", "S3"],
    experts=["E1", "E7", "B2", "B7", "S3"],
)


def sim(M, stream, rule, b, details=False):
    fixed = rule == "fixed"
    free = dict.fromkeys(M, 1 / 3) if fixed else {"all": 1.0}
    lock = defaultdict(int)
    events = []
    ledger = []
    denied = 0
    n = 0
    attempts = 0
    fee = b / 10000
    if details:
        realised = np.zeros(T)
        holding = np.zeros(T)
        cost = np.zeros(T)
        reserved = np.zeros(T)
    for key, o in stream:
        s = o.s
        a = o.asset
        if s < lock[a]:
            continue
        while events and events[0][0] <= s:
            _, k, amount, *_ = heapq.heappop(events)
            free[k] += amount
        k = a if fixed else "all"
        base = sum(free.values())
        for e, _, _, q, t, p, coin in events:
            base += q * (
                M[coin].c[s - 1] / p / (1 + fee) if rule == "equity" and t < s else 1
            )
        cap = {
            "fixed": 1,
            "small": 0.35,
            "half": 0.5,
            "equity": 0.5,
            "high": 0.7,
            "risk": 0.3 if o.risk > 0 else 0.6,
        }[rule]
        budget = min(free[k], base * cap)
        if budget < 1e-10:
            denied += 1
            continue
        free[k] -= budget
        assert min(free.values()) >= -1e-9
        lock[a] = o.end
        attempts += 1
        n += int(bool(o.legs))
        unused = budget
        for j, p, w, e, y in o.legs:
            q = budget * w
            unused -= q
            value = q * y / p * (1 - fee) / (1 + fee)
            heapq.heappush(events, (e, k, value, q, j, p, a))
            if details:
                reserved[s:j] += q
                holding[j:e] += q * M[a].c[j:e] / p / (1 + fee)
                cost[j:e] += q
                realised[e - 1] += value - q
                # Last minute is marked at the scheduled sale, including the exit charge.
                holding[e - 1] -= q * M[a].c[e - 1] / p / (1 + fee)
                cost[e - 1] -= q
                ledger.append([key, s, j, e, q, value])
        if unused > 1e-10:
            heapq.heappush(events, (o.cancel, k, unused, unused, T, 1, a))
            if details:
                reserved[s : o.cancel] += unused
                ledger.append([key, s, None, o.cancel, unused, unused])
    terminal = sum(free.values()) + sum(z[2] for z in events)
    if not details:
        return terminal - 1
    nav = 1 + realised.cumsum() + holding - cost
    cash = nav - holding - reserved
    # Cancelled cash is available at the next boundary, sales are recognised at preceding close.
    assert cash.min() > -1e-8 and abs(nav[-1] - terminal) < 1e-8
    return (
        dict(
            n=n,
            attempts=attempts,
            denied=denied,
            dd=(nav / np.maximum.accumulate(np.maximum(nav, 1)) - 1).min(),
            usage=np.mean(holding / nav),
            pending=np.mean(reserved / nav),
            idle=np.mean(cash / nav),
            y24=nav[527039] - 1,
            y25=terminal / nav[527039] - 1,
        ),
        nav[1439::1440],
        ledger,
    )


def run():
    M = universe()
    programs = specs(M)
    rows = []
    daily = {}
    records = []
    for regime, delay, bp in [("normal", 1, 5), ("hard", 5, 10), ("severe", 15, 20)]:
        orders = {k: build(spec, delay, bp) for k, spec in programs.items()}
        for group, keys in sets.items():
            for rule in ["fixed", "small", "half", "equity", "high", "risk"]:
                for priority in ["listed", "value"]:
                    stream = sorted(
                        [(k, o) for k in keys for o in orders[k]],
                        key=lambda item: (
                            item[1].s,
                            -item[1].score if priority == "value" else 0,
                        ),
                    )
                    key = "_".join([group, regime, rule, priority])
                    stats, daily[key], entries = sim(M, stream, rule, 12, True)
                    costs = {f"r{b}": sim(M, stream, rule, b) for b in [0, 5, 12, 20]}
                    assert abs(daily[key][-1] - 1 - costs["r12"]) < 1e-8
                    be = brentq(lambda b: sim(M, stream, rule, b), -100, 200)
                    rows.append(
                        dict(
                            name=key,
                            group=group,
                            scenario=regime,
                            rule=rule,
                            priority=priority,
                            be=be,
                            **stats,
                            **costs,
                        )
                    )
                    records.extend([[key, *z] for z in entries])
    pd.DataFrame(rows).to_csv(out / "portfolio.csv", index=False)
    pd.DataFrame(daily, index=pd.date_range("2024-01-01", "2025-12-31")).to_csv(
        out / "portfolio_daily.csv.gz", compression={"method": "gzip", "mtime": 0}
    )
    pd.DataFrame(
        records, columns="name strategy signal buy end reserved received".split()
    ).to_csv(
        out / "cash.csv.gz", index=False, compression={"method": "gzip", "mtime": 0}
    )


if __name__ == "__main__":
    run()
