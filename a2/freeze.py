"""Rebuild the three simplified portfolios and verify the selected paths."""

import json, hashlib
from allocate import *

config = json.load(open("a2/freeze.json"))
M = universe()
programs = specs(M)
curve = pd.read_csv(out / "portfolio_daily.csv.gz", index_col=0)
single = pd.read_csv(out / "daily.csv", index_col=0)
table = pd.read_csv(out / "portfolio.csv").set_index("name")
records = []
corr = []
attr = []
for tag, (delay, bp) in zip(
    ["normal", "hard", "severe"],
    config["execution_delay_minutes_and_extra_penetration_bp"],
):
    orders = {}
    for k, cfg in config["strategies"].items():
        m, mask, opts = programs[k]
        actual = dict(depth=0.5, wait=3, hold=24, exit="time")
        actual.update(opts)
        assert all(
            actual[field] == cfg[field] for field in ("depth", "wait", "hold", "exit")
        )
        orders[k] = build(programs[k], delay, bp)
    for name, settings in config["portfolios"].items():
        priority = settings["priority"]
        rule = settings["rule"]
        key = name.split("_")[0] + "_" + tag + "_" + rule + "_listed"
        stream = sorted(
            [(k, o) for k in priority for o in orders[k]], key=lambda z: z[1].s
        )
        stats, nav, ledger = sim(M, stream, rule, 12, True)
        assert np.allclose(nav, curve[key])
        for b in [0, 5, 12, 20]:
            assert np.isclose(sim(M, stream, rule, b), table.loc[key, "r" + str(b)])
        book = pd.DataFrame(ledger, columns="id signal buy end reserve paid".split())
        book["pnl"] = book.paid - book.reserve
        for leg, g in book.groupby("id"):
            attr.append([name, tag, leg, g.buy.notna().sum(), g.pnl.sum()])
        gain = book.pnl.sum()
        records.append(
            dict(
                name=name,
                scenario=tag,
                top3_share=book.pnl.nlargest(3).sum() / gain,
                **table.loc[key].drop(["name", "scenario"], errors="ignore").to_dict(),
            )
        )
        r = single[[f"{k}_{delay}_{bp}" for k in priority]].pct_change().fillna(0)
        for year in ["2024", "2025"]:
            mat = r[r.index.str.startswith(year)].corr()
            for i, j in __import__("itertools").combinations(range(len(priority)), 2):
                corr.append([name, tag, year, priority[i], priority[j], mat.iloc[i, j]])
pd.DataFrame(records).to_csv(out / "freeze.csv", index=False)
pd.DataFrame(
    attr, columns="portfolio scenario strategy trades pnl_in_initial_units".split()
).to_csv(out / "attribution.csv", index=False)
pd.DataFrame(
    corr, columns="portfolio scenario year first second correlation".split()
).to_csv(out / "correlations.csv", index=False)
print("Frozen portfolio checks passed")
