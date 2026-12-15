"""Ex post placebo retaining exactly as many proposals per expert-quarter."""

from economy import out, ends, run
import run as R
import numpy as np, pandas as pd
from collections import defaultdict


def bins(seq):
    bins = defaultdict(list)
    for r in seq:
        bins[r[3], np.searchsorted(ends, r[0].s, side="right") - 1].append(r)
    return bins


R.build()
rng = np.random.default_rng(4131)
records = []
for k, orig in [
    ("B_joint", "B2"),
    ("E_joint", "E1"),
    ("action_joint", "F2"),
    ("core_change", "F2"),
    ("core_rolling", "F2"),
    ("learn_rolling", "learn_always"),
]:
    base = bins(R.models[orig][0])
    chosen = bins(R.models[k][0])
    align = {
        (key.replace("B_joint", "B2").replace("E_joint", "E1"), q): v
        for (key, q), v in chosen.items()
    }
    assert not set(align) - set(base)
    for year in range(3):
        relevant = [(key, q) for key, q in base if q // 4 == year]

        def replay(seq):
            # Restore expert priority for minute ties, then re-run all orders from flat
            seq.sort(key=lambda r: (r[0].s, "EBS".index(r[0].a[0])))
            free = 1.0
            active = {}
            n = 0
            hours = 0
            for p, cap, _, _ in seq:
                for a in list(active):
                    end, v, _ = active[a]
                    if end <= p.s:
                        free += v
                        del active[a]
                if p.a in active or free < 1e-10:
                    continue
                cash = min(free, cap * (free + sum(z[2] for z in active.values())))
                free -= cash
                val = cash
                if p.j >= 0:
                    val *= p.sell / p.p * 0.9988 / 1.0012
                    n += 1
                    hours += (p.end - p.j) / 60
                active[p.a] = p.end, val, cash
            return sum(z[1] for z in active.values()) + free - 1, n, hours

        for iteration in range(-1, 200):
            seq = []
            for j in relevant:
                pick = align.get(j, [])
                if iteration == -1:
                    seq.extend(pick)
                else:
                    seq.extend(
                        base[j][i]
                        for i in rng.choice(len(base[j]), size=len(pick), replace=False)
                    )
            records.append([k, 2024 + year, iteration, len(seq), *replay(seq)])
z = pd.DataFrame(records, columns="model year draw proposals net fills hours".split())
z.to_csv(
    out / "placebo.csv.gz", index=False, compression={"method": "gzip", "mtime": 0}
)
results = []
for (k, y), g in z.groupby(["model", "year"]):
    a = g.iloc[0]
    r = g.iloc[1:]
    results.append(
        [
            k,
            y,
            a.net,
            a.fills,
            a.hours,
            r.net.median(),
            r.fills.median(),
            r.hours.median(),
            (r.net < a.net).mean(),
            r.net.quantile(0.05),
            r.net.quantile(0.95),
        ]
    )
pd.DataFrame(
    results,
    columns="model year actual fills hours random_median median_fills median_hours rank p05 p95".split(),
).to_csv(out / "placebo_summary.csv", index=False)
