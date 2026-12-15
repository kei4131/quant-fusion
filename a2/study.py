from ledger import *
from value import fit, root
from itertools import product


def masks(m):
    f = m.f
    up = f.trend > 2
    down = f.trend < -2
    common = up & (f.prob > 0.52)
    # Distinct structural families instead of multiple correlated low windows.
    low = f.fast1 | f.slow1 | f.low24 | f.low96 | f.dynamic
    density = f.node1 | f.dense | f.vwap
    pivot = f["pivot"] | f.flip
    independent = (low.astype(int) + density.astype(int) + pivot.astype(int)) >= 2
    v = m.value
    if m.asset == "ETH":
        pool = common & (f.zone | f.confluence)
        return dict(
            original=common & f.zone,
            union=pool,
            both=common & f.zone & f.confluence,
            distinct=common & independent,
            duplicates=common & f.confluence & ~independent,
            slow=pool & (f.accel <= 0),
            fast=pool & (f.accel > 0),
            value=pool & (v > 0),
            high=pool & (v > 0.002),
            families=common & (f.zone | independent),
        )
    if m.asset == "BTC":
        base = down & (f.lag24 > 1.5)
        ratio = f.lag36 / (0.1 + f.width) > 0.0536684323408055
        return dict(
            base=base,
            down=down,
            divergence=f.lag24 > 1.5,
            oversold=down & (f.pos < -2),
            both=base & (f.pos < -2),
            notOversold=base & (f.pos >= -2),
            ratio=down & ratio,
            combined=base & ratio,
            either=base | (down & ratio),
            highVol=base & (f.vol > 0),
            lowVol=base & (f.vol <= 0),
            recover=base & (f.m6 > 0),
            fall=base & (f.m6 <= 0),
            tree=base & (v > 0),
            lag12=down & (f.lag12 > 1.5),
            lag48=down & (f.lag48 > 1.5),
            lag72=down & (f.lag72 > 1.5),
        )
    old = (
        pd.read_csv("../quant-ai/a1/results/cards.csv")
        .set_index("idx")
        .reindex(m.full.index)
        .iloc[-len(f) :]
        .reset_index(drop=True)
    )
    return dict(
        zone=f.zone,
        long=f.slow1,
        downLong=f.slow1 & down,
        heavy=f.zone & (f.vol > 0),
        flush=f.zone & (f.wick > 0.5),
        old=f.zone & (f.wick > 0.5) & (old.decay > 0.52),
        oldLong=f.slow1 & (old.decay > 0.52),
    )


def experts(f):
    return dict(
        pull=(f.trend > 2) & f.zone & (f.accel < 0),
        reversal=(f.trend < -2) & (f.lag24 > 1.5),
        range=(abs(f.trend) <= 2) & f.zone,
        breakout=f.c > f.h.shift().rolling(48).max(),
        fake=(f.l < f.l.shift().rolling(48).min())
        & (f.c > f.l.shift().rolling(48).min()),
        shock=(f.risk > 0.3) & (f.m6 < -2) & (f.wick > 0),
    )


def study(asset):
    m = Market(asset)
    f = m.f
    value, hit = fit(m)
    states = masks(m)
    rows = []
    logs = []
    events = []

    def trial(name, mask, **kw):
        plans = m.plans(mask, **kw)
        book = choose(plans)
        stats = evaluate(book, m)[0]
        row = dict(
            name=name,
            asset=asset,
            mode=kw.get("mode", "fixed"),
            depth=kw.get("depth", 0.5),
            wait=kw.get("wait", 3),
            hold=kw.get("hold", 24),
            exit=kw.get("exit", "time"),
            delay=kw.get("delay", 1),
            bp=kw.get("bp", 5),
            opportunities=len(plans),
            **stats,
        )
        rows.append(row)
        logs.extend(ledger(name, book))

    for key, mask in states.items():
        i = (mask & f.usable).to_numpy()
        v = value[i]
        events.append(
            dict(
                asset=asset,
                state=key,
                n=i.sum(),
                fill=hit[i].mean(),
                mean_bp=1e4 * v.mean(),
                tail=(v > 0.05).mean(),
                p10=np.quantile(v, 0.1),
                p90=np.quantile(v, 0.9),
            )
        )
    for key, mask in experts(f).items():
        for mode in ["market", "fixed"]:
            trial(f"expert_{key}_{mode}", mask, mode=mode)
    if asset == "ETH":
        for key, mask in states.items():
            for ex in ["time", "vol", "adaptive", "scale", "protect", "trend"]:
                trial(f"{key}_{ex}", mask, exit=ex, depth=0.35)
        for k, mode, dep, ex in [
            ("original", "fixed", 0.5, "time"),
            ("union", "fixed", 0.35, "vol"),
            ("union", "dynamic", 0.35, "vol"),
            ("both", "fallback", 0.5, "vol"),
        ]:
            for delay, bp in product([0, 1, 5, 15], [0, 5, 10, 20]):
                trial(
                    f"A1_{k}_{mode}_{delay}_{bp}",
                    states[k],
                    mode=mode,
                    depth=dep,
                    exit=ex,
                    bp=bp,
                    delay=delay,
                )
        for k in ["both", "union", "slow", "families"]:
            for mode in [
                "fixed",
                "flex",
                "split",
                "partial",
                "fallback",
                "capped",
                "value",
            ]:
                for dep in [0.25, 0.35, 0.5]:
                    for wait in ([3] if mode in ["flex", "value"] else [1, 3, 5]):
                        trial(
                            f"entry_{k}_{mode}_{dep}_{wait}",
                            states[k],
                            mode=mode,
                            depth=dep,
                            wait=wait,
                            exit="vol",
                        )
    if asset == "BTC":
        for k, mask in states.items():
            for hold in [12, 24, 36, 48]:
                trial(f"{k}_{hold}", mask, hold=hold)
            for ex in ["vol", "scale", "recover", "adaptive", "protect"]:
                trial(f"{k}_{ex}", mask, exit=ex)
        for k in ["base", "combined", "ratio", "tree"]:
            for dep, w in product([0.25, 0.5, 0.75], [1, 3, 5]):
                trial(f"entry_{k}_{dep}_{w}", states[k], depth=dep, wait=w)
    if asset == "SOL":
        for k, mask in states.items():
            trial(k, mask)
            for field, cut in [
                ("value", 0),
                ("state", 0),
                ("safe", 0),
                ("compressed", 0),
                ("tail", 0.1),
                ("stateTail", 0.1),
                ("treeTail", 0.1),
            ]:
                for hold in [12, 24, 36]:
                    trial(
                        f"{k}_{field}_{hold}", mask & (m.cards[field] > cut), hold=hold
                    )
    pd.DataFrame(events).to_csv(root / (asset + "_events.csv"), index=False)
    pd.DataFrame(rows).to_csv(out / (asset + ".csv"), index=False)
    pd.DataFrame(logs, columns=columns).to_csv(
        out / (asset + "_orders.csv.gz"),
        index=False,
        compression={"method": "gzip", "mtime": 0},
    )
    pd.DataFrame(dict(value=m.value, expiry=getattr(m, "expiry", 0))).to_csv(
        root / (asset + "_values.csv"), index=False
    )
    print(asset, len(rows), flush=True)


if __name__ == "__main__":
    for a in ["ETH", "BTC", "SOL"]:
        study(a)
