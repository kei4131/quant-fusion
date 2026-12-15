"""Post-observation mechanism combinations. Rebuild minute paths, leave learned decisions fixed."""

import run as R
from locked import plans
from dataclasses import replace
import numpy as np, pandas as pd
from economy import out, evaluate
from gates import estimate, route
from concurrent.futures import ProcessPoolExecutor


def scenario(label, delay, bp):
    keys = ["B_joint", "E_joint", "E1", "B2", "S3", "S_quality", "E_retest"]
    b = {}
    for key in keys:
        asset = {"B": "BTC", "E": "ETH", "S": "SOL"}[key[0]]
        orig = {"B": "B2", "E": "E1", "S": "S3"}[key[0]]
        idx = [p.s // 60 - 1 for p in R.book[key]]
        mask = np.zeros(len(R.f[asset]), bool)
        mask[idx] = True
        if key != "E_retest":
            b[key] = [
                replace(p, key=key) for p in plans(orig, mask, R.f, R.P, delay, bp)
            ]
        else:
            b[key] = []
            for p in R.book[key]:
                P = R.P["ETH"]
                t = p.s + 60
                if t >= len(P) or P[t - 1, 3] <= P[p.s - 1, 3]:
                    b[key].append(p)
                    continue
                j = t + delay
                hit = np.flatnonzero(P[j : t + 60, 2] < p.limit * (1 - bp / 1e4))
                if not len(hit):
                    b[key].append(
                        replace(
                            p,
                            j=-1,
                            end=min(t + 60, len(P)),
                            sell=0.0,
                            post=j,
                            status="expired" if t + 60 <= len(P) else "pending",
                        )
                    )
                else:
                    j += int(hit[0])
                    end = (
                        j // 60
                        + (12 if R.f["ETH"].risk.iat[p.s // 60 - 1] > 0.15 else 24)
                    ) * 60
                    b[key].append(
                        replace(
                            p,
                            j=j,
                            end=min(end, len(P)),
                            sell=P[min(end, len(P)) - 1, 3],
                            post=t + delay,
                            status="closed" if end <= len(P) else "marked",
                        )
                    )
    if label == "normal":
        for k in keys:
            assert b[k] == [replace(p, key=k) for p in R.book[k]], k
    sets = {
        "base": ["E1", "B2", "S3"],
        "joint": ["E_joint", "B_joint", "S3"],
        "quality": ["E1", "B2", "S_quality"],
        "jointQ": ["E_joint", "B_joint", "S_quality"],
        "retest": ["E_retest", "B_joint", "S3"],
        "retestQ": ["E_retest", "B_joint", "S_quality"],
    }
    hist = estimate(b, R.f, keys, False)
    res = []
    trades = []
    nav = {}
    for name, ks in sets.items():
        for mode in (
            ["always", "change", "risk", "thirds"]
            if name in ("joint", "base", "retestQ")
            else ["always"]
        ):
            fixed = mode == "thirds"
            stream = route(ks, "always" if fixed else mode, b, hist)
            if fixed:
                stream = [(p, 1, v, k) for p, _, v, k in stream]
            tag = "_".join([label, name, mode])
            r, g, d = evaluate(tag, stream, R.P, fixed)
            res.extend(r)
            trades.append(g)
            nav[tag] = d
    return res, pd.concat(trades), nav


if __name__ == "__main__":
    R.build()
    rows = []
    orders = []
    daily = {}
    with ProcessPoolExecutor(3) as pool:
        jobs = [
            pool.submit(scenario, *cfg)
            for cfg in [("normal", 1, 5), ("hard", 5, 10), ("severe", 15, 20)]
        ]
        for j in jobs:
            r, g, v = j.result()
            rows.extend(r)
            orders.append(g)
            daily.update(v)
    m = pd.DataFrame(rows)
    for label in ["normal", "hard", "severe"]:
        mask = m.model.str.startswith(label)
        for mode in ("always", "thirds"):
            m.loc[mask, "delta_" + mode] = m.loc[mask, "period"].map(
                m[m.model == label + "_base_" + mode].set_index("period").r12
            )
            m.loc[mask, "delta_" + mode] = (
                m.loc[mask, "r12"] - m.loc[mask, "delta_" + mode]
            )
    m.to_csv(out / "second.csv", index=False)
    pd.concat(orders).to_csv(
        out / "second_orders.csv.gz",
        index=False,
        compression={"method": "gzip", "mtime": 0},
    )
    pd.DataFrame(
        daily, index=pd.date_range("2024", periods=len(v[next(iter(v))]), freq="D")
    ).to_csv(out / "second_daily.csv")
