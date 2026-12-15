import sys, json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, brier_score_loss

M = Path("../quant-math")
A = Path("../quant-ai")
sys.path[:0] = ["src", str(M / "src"), str(A / "src")]
from engine import load, execute, stats
from zones import measure, label
from discovery import search, recall

conversion = []
checks = []
local = []
detail = []
paths = []
sleeves = {}
holdings = {}
zones = []
pred = []
economy = []
models = {}
ledgers = []
pool = []
for a in ["BTC", "ETH", "SOL"]:
    d = load(a)
    f = measure(d)
    r = label(d).to_numpy()
    atr = f.atr.to_numpy()
    valid = f.valid.to_numpy() & label(d, 27).notna().to_numpy()
    tr = valid & (d.t.shift(-27) < "2024").to_numpy()
    te = valid & (d.t >= "2024").to_numpy()
    hours = (d.t >= "2024").sum()
    names = list(f.columns[:9])
    x = {n: f[n].to_numpy() for n in names}
    for side in [1, -1]:
        for kind in ["fast", "slow", "node"]:
            flag = f[kind + str(side)].to_numpy()
            for stage, mask in [("fit", tr), ("explore", te)]:
                ix = mask & flag
                z = side * r[ix] * 1e4
                zones.append(
                    dict(
                        asset=a,
                        side=side,
                        zone=kind,
                        stage=stage,
                        n=len(z),
                        mean=z.mean(),
                        median=np.median(z),
                        positive=(z > 0).mean(),
                        p10=np.quantile(z, 0.1),
                        p90=np.quantile(z, 0.9),
                    )
                )
    flags = ["fast1", "slow1", "node1"]
    touch = f[flags].any(axis=1).to_numpy()
    X = f[names + flags].to_numpy(dtype=float)
    y = (r > 0).astype(int)
    fit = tr & touch
    test = te & touch
    lr = LogisticRegression(C=0.1, max_iter=500).fit(X[fit], y[fit])
    prob = np.zeros(len(d))
    prob[test] = lr.predict_proba(X[test])[:, 1]
    knn = np.zeros(len(d))
    knn[test] = recall(X, y, fit, test)
    for key, p in [
        ("base", np.full(len(d), y[fit].mean())),
        ("logit", prob),
        ("memory", knn),
    ]:
        pred.append(
            dict(
                asset=a,
                model=key,
                train=fit.sum(),
                n=test.sum(),
                auc=roc_auc_score(y[test], p[test]),
                brier=brier_score_loss(y[test], p[test]),
                actual=y[test].mean(),
                forecast=p[test].mean(),
            )
        )
    models[a] = dict(
        features=names + flags, coef=lr.coef_.tolist(), intercept=lr.intercept_.tolist()
    )
    scores, trace, elite, sig = search(x, tr & (d.t.dt.hour % 12 == 0).to_numpy(), r)
    for i, s in enumerate(scores):
        pool.append(dict(asset=a, id=i, elite=i in elite, **s))
    (A / f"results/{a}.json").write_text(
        json.dumps(dict(trace=trace, elite=elite), indent=1)
    )
    factor = sig[elite[0]]
    votes = sig[elite].sum(axis=0) >= 2
    up = x["trend"] > 2
    states = dict(
        all=np.ones(len(d), bool),
        up=up,
        flat=abs(x["trend"]) <= 2,
        down=x["trend"] < -2,
    )
    routes = dict(
        market=te,
        factor=factor,
        policy=sig[trace[-1][-1]],
        vote=votes,
        zone=touch,
        prob=touch & (prob > 0.52),
        memory=touch & (knn > 0.52),
        joint=touch & (prob > 0.52) & factor,
        blend=touch & (prob > 0.52) & votes,
        zone_factor=touch & factor,
        zone_vote=touch & votes,
    )
    for name, route in routes.items():
        for state, condition in states.items():
            ids = np.flatnonzero(te & route & condition)
            for mode in ["open", "pull", "confirm"]:
                for hold in [6, 12, 24]:
                    for bracket in [False, True]:
                        orders, t = execute(d, atr, ids, mode, hold, bracket)
                        row = dict(
                            asset=a,
                            route=name,
                            state=state,
                            entry=mode,
                            hold=hold,
                            bracket=bracket,
                        )
                        economy.append(dict(**row, **stats(d, orders, t, hours)))
                        if (
                            state == "all"
                            and mode == "open"
                            and hold == 12
                            and not bracket
                        ):
                            for i, j, k, b, s, why in t:
                                ledgers.append(
                                    dict(
                                        asset=a,
                                        route=name,
                                        signal=d.t[i],
                                        entry=d.t[j],
                                        end=d.t[k],
                                        gross=s / b - 1,
                                        net=s / b * 0.9988 / 1.0012 - 1,
                                    )
                                )
    # Secondary exploration after inspecting the grid. Keep 2026 untouched.
    from itertools import product

    for target in [1, 2]:
        # First move of +/- target ATR from next open. Ambiguous ties and timeout are not wins.
        upper = np.array(
            [d.h.shift(-k) >= d.o.shift(-1) + target * f.atr for k in range(1, 13)]
        )
        lower = np.array(
            [d.l.shift(-k) <= d.o.shift(-1) - target * f.atr for k in range(1, 13)]
        )
        tu = np.where(upper.any(axis=0), upper.argmax(axis=0) + 1, 13)
        tl = np.where(lower.any(axis=0), lower.argmax(axis=0) + 1, 13)
        hit = (tu < tl).astype(int)
        model = LogisticRegression(C=0.1, max_iter=500).fit(X[fit], hit[fit])
        ph = model.predict_proba(X[test])[:, 1]
        models[a][f"first_{target}"] = dict(
            coef=model.coef_.tolist(), intercept=model.intercept_.tolist()
        )
        for threshold in [0, 0.35, 0.4, 0.5, 0.55]:
            ids = np.flatnonzero(test)[ph > threshold]
            orders, t = execute(d, atr, ids, "open", 12, True, barrier=target)
            conversion.append(
                dict(
                    asset=a,
                    target=target,
                    threshold=threshold,
                    **stats(d, orders, t, hours),
                )
            )
        paths.append(
            dict(
                asset=a,
                atr=target,
                n=test.sum(),
                win=hit[test].mean(),
                ties=((tu == tl) & (tu < 13) & test).sum(),
                timeout=((tu == 13) & (tl == 13) & test).sum(),
                auc=roc_auc_score(hit[test], ph),
                brier=brier_score_loss(hit[test], ph),
                base=brier_score_loss(hit[test], np.full(test.sum(), hit[fit].mean())),
            )
        )
    plan = {
        "BTC": ("joint", "confirm", 12),
        "ETH": ("prob", "pull", 24),
        "SOL": ("memory", "pull", 24),
    }
    name, mode, basehold = plan[a]
    context = te & touch & (up if a != "BTC" else True)
    score = knn if a == "SOL" else prob

    def evaluate(mask, hold, depth=0.5, wait=3):
        return execute(d, atr, np.flatnonzero(mask), mode, hold, False, depth, wait)

    for level, hold, depth, wait in product(
        [0.50, 0.52, 0.54],
        [12, 18, 24],
        ([0.25, 0.5, 0.75] if mode == "pull" else [0.5]),
        ([1, 2, 3] if mode == "pull" else [3]),
    ):
        mask = context & (score > level) & (factor if a == "BTC" else True)
        orders, t = evaluate(mask, hold, depth, wait)
        local.append(
            dict(
                asset=a,
                level=level,
                hold=hold,
                depth=depth,
                wait=wait,
                **stats(d, orders, t, hours),
            )
        )
    selected = te & routes[name] & (up if a != "BTC" else True)
    orders, t = evaluate(selected, basehold)
    rng = np.random.default_rng(4131)
    rand = []
    for rep in range(500):
        draw = rng.choice(np.flatnonzero(context), size=selected.sum(), replace=False)
        _, randomtrades = evaluate(np.isin(np.arange(len(d)), draw), basehold)
        rand.append(
            np.prod([b / p * 0.9988 / 1.0012 for i, j, k, p, b, _ in randomtrades]) - 1
        )
    for i, j, k, p, b, why in t:
        detail.append(
            dict(
                asset=a,
                signal=d.t[i],
                entry=d.t[j],
                end=d.t[k],
                price=p,
                exit=b,
                score=score[i],
                net=b / p * 0.9988 / 1.0012 - 1,
            )
        )
    net = np.array([b / p * 0.9988 / 1.0012 - 1 for i, j, k, p, b, _ in t])
    monthly = (
        pd.Series(np.log1p(net), index=[d.t[k] for i, j, k, p, b, _ in t])
        .resample("MS")
        .sum()
        .reindex(pd.date_range("2024-01", "2025-12", freq="MS"), fill_value=0)
    )
    boot = np.expm1(rng.choice(monthly.to_numpy(), (5000, 24)).sum(axis=1))
    checks.append(
        dict(
            asset=a,
            yr24=np.expm1(monthly.iloc[:12].sum()),
            yr25=np.expm1(monthly.iloc[12:].sum()),
            drop3=np.prod(1 + np.sort(net)[:-3]) - 1,
            positive_months=(monthly > 0).sum(),
            boot05=np.quantile(boot, 0.05),
            boot95=np.quantile(boot, 0.95),
            random_median=np.median(rand),
            random95=np.quantile(rand, 0.95),
            random_ge=(np.array(rand) >= np.prod(1 + net) - 1).mean(),
            **stats(d, orders, t, hours),
        )
    )
    # Separate fully funded sleeves without rebalancing, hourly liquidation marks.
    nav = np.ones(len(d))
    used = np.zeros(len(d))
    for i, j, k, p, b, _ in t:
        nav[j:k] = nav[j - 1] * d.c.iloc[j:k] / p / 1.0012
        nav[k:] = nav[j - 1] * b / p * 0.9988 / 1.0012
        used[j : k + 1] = 1
    sleeves[a] = pd.Series(nav, index=d.t).loc["2024":]
    holdings[a] = pd.Series(used, index=d.t).loc["2024":]
    print(a, flush=True)
for rows, file in [
    (zones, M / "results/zones.csv"),
    (pred, M / "results/prediction.csv"),
    (pool, A / "results/search.csv"),
    (economy, "results/grid.csv"),
    (ledgers, "results/trades.csv"),
]:
    pd.DataFrame(rows).to_csv(file, index=False, float_format="%.10g")
(M / "results/logit.json").write_text(json.dumps(models, indent=2))

for rows, file in [
    (conversion, "results/conversion.csv"),
    (checks, "results/checks.csv"),
    (local, "results/local.csv"),
    (detail, "results/candidates.csv"),
    (paths, M / "results/first.csv"),
]:
    pd.DataFrame(rows).to_csv(file, index=False, float_format="%.10g")
nav = pd.DataFrame(sleeves)
assert not nav.isna().any().any()
nav["portfolio"] = nav.mean(axis=1)
nav["occupied"] = (pd.DataFrame(holdings) * nav[list(sleeves)]).sum(axis=1) / nav[
    list(sleeves)
].sum(axis=1)
nav.resample("D").last().to_csv("results/daily.csv", float_format="%.10g")
print(
    nav.iloc[-1],
    nav.occupied.mean(),
    (nav.portfolio / nav.portfolio.cummax() - 1).min(),
)
