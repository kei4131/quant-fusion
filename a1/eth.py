from replay import *

m = Market("ETH")
f = m.f
up = f.trend > 2
prob = f.prob > 0.52
base = up & prob & f.zone
for bp in [0, 2, 5, 10, 20]:
    for delay in [0, 1, 5, 15]:
        m.run(f"base_{bp}_{delay}", base, bp=bp, delay=delay, save=True)
for mode in ["market", "confirm", "confirmPull", "split", "fallback", "dynamic"]:
    for delay in [0, 5, 15]:
        m.run(
            mode + str(delay),
            base,
            mode=mode,
            delay=delay,
            bp=0 if mode in ["market", "confirm"] else 5,
            save=True,
        )
zones = "zone fast1 slow1 node1 pivot flip vwap dense low24 low96 dynamic fresh repeat confluence".split()
states = dict(
    up=up,
    strong=f.trend > 6,
    early=up & (f.duration < 24),
    mature=up & (f.duration >= 24),
    accelerating=up & (f.accel > 0),
    slowing=up & (f.accel <= 0),
    narrow=up & (f.width < 10),
    wide=up & (f.width >= 10),
    shallow=up & (f.depth < 4),
    deep=up & (f.depth >= 4),
    expanding=up & (f.risk > 0),
    quiet=up & (f.risk <= 0),
    breakout=up & f.breakout,
    below=up & f.failed,
    above=up & ~f.failed,
)
for z in zones:
    for k, s in states.items():
        for p in [True, False]:
            m.run(f"{z}:{k}:{int(p)}", f[z] & s & (prob if p else True), bp=5, delay=1)
for mode in ["pull", "market"]:
    for ex in [
        "time",
        "trend",
        "trail",
        "protect",
        "reverse",
        "vol",
        "target",
        "scale",
    ]:
        for h in ([6, 12, 18, 24] if ex == "time" else [24]):
            m.run(
                f"ex_{mode}_{ex}_{h}",
                base,
                mode=mode,
                bp=5 if mode == "pull" else 0,
                delay=1,
                hold=h,
                exit=ex,
                save=True,
            )
for zone, area in [
    ("original", f.zone),
    ("multi", f.confluence),
    ("union", f.zone | f.confluence),
    ("both", f.zone & f.confluence),
]:
    for risk in ["time", "vol"]:
        for mode in ["pull", "dynamic", "market", "fallback"]:
            for bp, delay in (
                [(0, 1), (0, 5), (0, 15)]
                if mode == "market"
                else [(0, 0), (5, 1), (10, 5), (20, 15)]
            ):
                m.run(
                    f"round2_{zone}_{risk}_{mode}_{bp}_{delay}",
                    area & prob & up,
                    mode=mode,
                    delay=delay,
                    bp=bp,
                    exit=risk,
                    save=True,
                )
for bp in [0, 2, 5, 10, 20]:
    for delay in [1, 5, 15]:
        for refresh in [15, 30, 60]:
            m.run(
                f"stress_{bp}_{delay}_{refresh}",
                (f.zone | f.confluence) & prob & up,
                "dynamic",
                bp=bp,
                delay=delay,
                exit="vol",
                refresh=refresh,
            )
# Is the broader area applying the original probability outside its training domain?
for label, area in [
    ("onlyNew", f.confluence & ~f.zone),
    ("onlyOld", f.zone & ~f.confluence),
    ("shared", f.zone & f.confluence),
]:
    m.run(label, area & prob & up, "dynamic", bp=5, delay=1, exit="vol")
# Refit the direction model on the expanded zone population using only completed development labels.
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score
import json

d = m.full
fields = json.load(open("../quant-math/results/logit.json"))["ETH"]["features"]
extra = [
    "pivot",
    "vwap",
    "dense",
    "flip",
    "confluence",
    "depth",
    "width",
    "accel",
    "duration",
    "breakout",
]
tr = d.usable & (d.zone | d.confluence) & (d.t.shift(-27) < "2024")
test = f.usable & (f.zone | f.confluence)
models = {}
for name, features in [
    ("transfer", []),
    ("refit", fields),
    ("expanded", fields + extra),
]:
    score = f.prob
    if features:
        lr = LogisticRegression(C=0.1, max_iter=1000).fit(
            d.loc[tr, features], d.ret12[tr] > 0
        )
        score = pd.Series(lr.predict_proba(f[features])[:, 1])
        models[name] = dict(
            fields=features, coef=lr.coef_.tolist(), intercept=lr.intercept_.tolist()
        )
    else:
        models[name] = {}
    models[name].update(
        n=int(test.sum()),
        auc=roc_auc_score(f.ret12[test] > 0, score[test]),
        brier=brier_score_loss(f.ret12[test] > 0, score[test]),
    )
    for threshold in [0.5, 0.52, 0.54]:
        for mode in ["dynamic", "pull"]:
            for bp, delay in [(5, 1), (10, 5), (20, 15)]:
                m.run(
                    f"model_{name}_{threshold}_{mode}_{bp}",
                    test & up & (score > threshold),
                    mode=mode,
                    bp=bp,
                    delay=delay,
                    exit="vol",
                    depth=0.35,
                    save=(threshold == 0.52),
                )
Path("../quant-math/a1/results/eth_models.json").write_text(
    json.dumps(models, indent=2)
)
m.dump()
