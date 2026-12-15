from replay import *
from memory import memory

m = Market("SOL")
d = m.full
f = m.f
cards = memory(d)
tail = d.loc[cards.index].copy()
tail["outcome"] = cards.actual
tail["extreme"] = cards.actual > 0.05
tail["up"] = tail.trend > 2
tail["flush"] = tail.wick > 0.5
tail["expand"] = tail.risk > 0
tail["heavy"] = tail.vol > 0
tail["draw"] = tail.depth > 5
groups = []
for state, sel in [
    ("all", np.ones(len(tail), bool)),
    ("up", tail.up),
    ("flat", tail.trend.abs() <= 2),
    ("down", tail.trend < -2),
]:
    for z in [
        "zone",
        "slow1",
        "flush",
        "expand",
        "heavy",
        "draw",
        "confluence",
        "breakout",
    ]:
        g = tail[sel & tail[z]]
        groups.append(
            [state, z, len(g), g.extreme.sum(), g.extreme.mean(), g.outcome.mean()]
        )
pd.DataFrame(
    groups, columns="state feature n extreme frequency net_per_signal".split()
).to_csv("../quant-math/a1/results/tails.csv", index=False)
scores = cards.reindex(d.index).iloc[-len(f) :].reset_index(drop=True)
for zone, area in [
    ("zone", f.zone),
    ("long", f.slow1),
    ("flush", f.zone & (f.wick > 0.5)),
    ("heavy", f.zone & (f.vol > 0)),
]:
    for state, condition in [
        ("up", f.trend > 2),
        ("down", f.trend < -2),
        ("all", True),
    ]:
        for key in [
            "none",
            "frozen",
            "k20",
            "k80",
            "k200",
            "regime",
            "decay",
            "outcome",
            "advantage",
            "tail",
            "blend",
            "compact",
        ]:
            cut = {"outcome": 0, "advantage": 0, "tail": 0.04}.get(key, 0.52)
            ok = True if key == "none" else scores[key] > cut
            for bp in [0, 5, 10]:
                m.run(
                    f"{zone}_{state}_{key}_{bp}",
                    area & condition & ok,
                    bp=bp,
                    delay=int(bp > 0),
                    save=(zone == "zone" and state == "up")
                    or (zone in ["long", "flush"] and state == "all"),
                )
m.dump()
