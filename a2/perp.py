from ledger import *
import glob

f = pd.read_pickle("cache/BTC.pkl").query("t>='2024'").reset_index(drop=True)


def read(key):
    return pd.concat(
        [pd.read_csv(p) for p in sorted(glob.glob("cache/a1/BTCUSDT-" + key + "*"))],
        ignore_index=True,
    )


p = read("1h")
assert pd.to_datetime(p.open_time, unit="ms").equals(f.t)
fund = read("fundingRate")
assert (fund.funding_interval_hours == 8).all()
rates = pd.Series(
    fund.last_funding_rate.to_numpy(),
    index=pd.to_datetime(fund.calc_time, unit="ms").dt.floor("h"),
)
assert rates.index.equals(pd.DatetimeIndex(f.t[::8]))
o = p.open.to_numpy()
c = p.close.to_numpy()
# Assume settlement precedes a trade at the same hour. Approximate funding notional with contract open.
flows = rates.reindex(f.t, fill_value=0).to_numpy() * o
flows = np.cumsum(flows)

# Use only rates already settled by the signal and the closed spot/perp basis.
known = rates.reindex(f.t, method="ffill").to_numpy()
basis = c / f.c.to_numpy() - 1
regimes = dict(
    all=True,
    paid=known > 0.0001,
    premium=basis > 0,
    down=f.trend < -2,
    fade=f.accel < 0,
    rich=(known > 0) & (basis > 0),
)
signals = dict(
    rejection=f.res & (f.wick < -0.5),
    failure=(f.h > f.h.shift().rolling(48).max())
    & (f.c < f.h.shift().rolling(48).max()),
    breakdown=f.c < f.l.shift().rolling(48).min(),
    exhaust=(f.m24 > 2) & (f.body < 0),
    stretch=f.res & (f.lagfactor < -1),
)
rows = []
ledger = []
for region, z in signals.items():
    for state, s in regimes.items():
        for h in [6, 12, 24]:
            for confirm in [0, 1]:
                key = f"{region}_{state}_{h}_{confirm}"
                last = 0
                returns = []
                prices = []
                funds = []
                marks = []
                nav = 1
                for i in np.flatnonzero(z & s & f.usable):
                    j = i + 1 + confirm
                    k = j + h
                    if i + 1 < last or (confirm and f.c[i + 1] >= f.c[i]):
                        continue
                    last = k
                    # Linear USD-M, one unit notional per equity, fee on both notionals.
                    delta = 1 - o[k] / o[j]
                    funding = (flows[k] - flows[j]) / o[j]
                    gross = delta + funding
                    net = gross - 0.0012 * (1 + o[k] / o[j])
                    path = 2 - c[j:k] / o[j] + (flows[j:k] - flows[j]) / o[j] - 0.0012
                    assert path.min() > 0.25
                    marks.extend(nav * path)
                    nav *= 1 + net
                    marks.append(nav)
                    prices.append(delta)
                    funds.append(funding)
                    returns.append(net)
                    ledger.append([key, j, k, delta, funding, net, nav])
                if not returns:
                    rows.append(dict(name=key, n=0))
                    continue
                eq = np.r_[1, marks]
                r = np.array(prices)
                g = r + np.array(funds)

                def total(b):
                    return np.prod(1 + g - b / 10000 * (2 - r)) - 1

                rows.append(
                    dict(
                        name=key,
                        n=len(g),
                        price=np.prod(1 + r) - 1,
                        dd=(eq / np.maximum.accumulate(eq) - 1).min(),
                        exposure=len(g) * h / len(f),
                        drop3=np.prod(1 + np.sort(returns)[:-3]) - 1,
                        be=brentq(total, -1000, 1000),
                        **{f"r{b}": total(b) for b in [0, 5, 12, 20]},
                    )
                )
pd.DataFrame(rows).to_csv(out / "short.csv", index=False)
pd.DataFrame(
    ledger, columns="name start_hour end_hour price_return funding net nav".split()
).to_csv(
    out / "short_orders.csv.gz", index=False, compression={"method": "gzip", "mtime": 0}
)
