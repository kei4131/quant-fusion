from replay import *
from language import vm, vocab, leaves
from scipy.special import expit
from sklearn.ensemble import HistGradientBoostingClassifier
import json

m = Market("BTC")
f = m.f
d = m.full
a0 = f.lagfactor > 1.06936429
base = f.zone & (f.prob > 0.52)
m.run("A0", base & a0, "confirm", hold=12, save=True)
m.run("A0down", a0 & (f.trend < -2), save=True)
for k in [6, 12, 24, 36, 48, 72]:
    z = f["lag" + str(k)]
    for h in [6, 12, 18, 24]:
        for cut in [0.5, 1, 1.5]:
            for label, condition, mode in [
                ("joint", base, "confirm"),
                ("down", f.trend < -2, "pull"),
            ]:
                m.run(
                    f"{label}_{k}_{cut}_{h}",
                    condition & (z > cut),
                    mode,
                    hold=h,
                    bp=5 if mode == "pull" else 0,
                    delay=1,
                )
fields = [
    "lagfactor",
    "lag6",
    "lag12",
    "lag36",
    "lag48",
    "trend",
    "risk",
    "wick",
    "depth",
    "accel",
    "prob",
]
tr = d.zone & d.usable & (d.t.shift(-27) < "2024") & (d.c.shift(-1) > d.c)
tree = HistGradientBoostingClassifier(
    max_iter=60, max_leaf_nodes=7, l2_regularization=4, random_state=4131
).fit(d.loc[tr, fields], (d.c.shift(-13) > d.o.shift(-2) * 1.0024)[tr])
treep = tree.predict_proba(f[fields])[:, 1]
x = {k: d[k].fillna(0).to_numpy(float) for k in leaves}
elite = pd.read_csv("../quant-ai/a1/results/elite.csv")
for row in elite[elite.chosen].itertuples():
    z = vm([vocab.index(t) for t in row.formula.split()], x)[-len(f) :]
    scale = max(0.001, np.std(vm([vocab.index(t) for t in row.formula.split()], x)[tr]))
    strength = expit((z - row.cut) / scale)
    mix = (
        0.55 * strength
        + 0.25 * expit(25 * (f.prob - 0.52))
        + 0.20 * expit(f.lagfactor - 1)
    )
    for name, ok in [
        ("solo", z > row.cut),
        ("joint", (z > row.cut) & base),
        ("continuous", mix > 0.56),
        ("tree", (treep > 0.50) & (z > row.cut)),
        ("sizing", mix > 0.5),
        ("union", base & ((z > row.cut) | a0)),
    ]:
        for h in [12, 18, 24]:
            for delay in [0, 5]:
                key = f"{row.method}_{row.seed}_{name}_{h}_{delay}"
                m.run(
                    key,
                    f.zone & ok,
                    "confirm",
                    delay=delay,
                    hold=h,
                    size=(
                        np.minimum(1, 4 * (mix.to_numpy() - 0.45))
                        if name == "sizing"
                        else None
                    ),
                    save=h == 12 or delay == 5,
                )
for delay in [0, 1, 5, 15]:
    m.run(f"original_{delay}", base & a0, "confirm", delay=delay, hold=12, save=True)
    for k in [24, 72]:
        for cut in [0.5, 1, 1.5, 2]:
            for bp in [0, 5, 10, 20]:
                m.run(
                    f"pressure_{k}_{cut}_{bp}_{delay}",
                    (f.trend < -2) & (f["lag" + str(k)] > cut),
                    bp=bp,
                    delay=delay,
                    save=cut == 1.5 and k == 24,
                )
# Decompose the Transformer 4132 winner. The two operands have different economic meaning.
winner = elite.query("method=='transformer' and seed==4132 and chosen").iloc[0]
for part, seq in [
    ("rank", "rank24 corr24 neg wick mean12 abs lag36"),
    ("reversal", "neg lag12"),
    ("both", winner.formula),
]:
    values = vm([vocab.index(t) for t in seq.split()], x)[-len(f) :]
    for cutoff in [0.10, winner.cut, 0.20]:
        for delay in [0, 5]:
            m.run(
                f"ablate_{part}_{cutoff:.4f}_{delay}",
                f.zone & (values > cutoff),
                "confirm",
                delay=delay,
                hold=12,
            )
m.dump()
