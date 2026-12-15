"""Matched interventions on the SOL card metric and BTC anchoring."""

from candidates import *
from sklearn.preprocessing import StandardScaler
from value import features, payoff
from sklearn.metrics import roc_auc_score
import json


def run():
    M = universe()
    m = M["SOL"]
    d = m.full
    f = m.f
    v, _, mae = payoff(d, 0.5)
    valid = d.zone & d.usable & (d.t.diff(245) == pd.Timedelta(hours=245))
    fit = (
        valid
        & (d.t.shift(-30) < "2024")
        & (d.t.shift(-30) - d.t == pd.Timedelta(hours=30))
    )
    x = StandardScaler().fit(d.loc[fit, features]).transform(d[features])
    weights = np.sqrt(
        0.25
        + len(features)
        * np.array(json.load(open(root / "SOL.json"))["tail_importance"])
    )
    hist = np.flatnonzero(valid)
    scores = []
    for i in hist[d.t.iloc[hist].to_numpy() >= np.datetime64("2024-01-01")]:
        js = hist[hist + 27 < i]
        row = dict(idx=i, actual=v[i], extreme=int(v[i] > 0.05))
        for tag, scale in [("raw", 1), ("learned", weights)]:
            dist = np.linalg.norm((x[js] - x[i]) * scale, axis=1)
            order = np.argsort(dist)
            for mode in [
                "rolling",
                "static",
                "recent",
                "slow",
                "phase0",
                "phase1",
                "phase2",
            ]:
                if mode == "static":
                    ix = order[fit.to_numpy()[js[order]]][:100]
                elif mode.startswith("phase"):
                    ix = order[js[order] % 3 == int(mode[-1])][:60]
                else:
                    ix = order[:100]
                j = js[ix]
                half = {"static": 1e20, "recent": 2160, "slow": 8760}.get(mode, 4380)
                w = np.exp2(-(i - j) / half) / (0.1 + dist[ix])
                row[f"{tag}_{mode}"] = np.average(v[j] + 0.15 * mae[j], weights=w)
                row[f"{tag}_{mode}_tail"] = np.average(v[j] > 0.05, weights=w)
        scores.append(row)
    df = pd.DataFrame(scores).set_index("idx")
    df.to_csv("../quant-ai/a2/results/distance.csv")
    results = []
    log = []
    for key in df.columns[2:]:
        score = df[key].reindex(d.index).to_numpy()[-len(f) :]
        auc = roc_auc_score(df.extreme, df[key])
        is_tail = key.endswith("_tail")
        for hold in ([24] if is_tail else [24, 36]):
            mask = f.slow1 if is_tail else f.zone & (f.wick > 0.5)
            name = key + "_" + str(hold)
            book = choose(m.plans(mask & (score > (0.1 if is_tail else 0)), hold=hold))
            results.append(dict(name=name, auc=auc, **evaluate(book, m)[0]))
            log.extend(ledger(name, book))
    for hold in [24, 36]:
        name = "no_memory_" + str(hold)
        book = choose(m.plans(f.zone & (f.wick > 0.5), hold=hold))
        results.append(dict(name=name, **evaluate(book, m)[0]))
        log.extend(ledger(name, book))
    pd.DataFrame(results).to_csv(out / "distance.csv", index=False)
    pd.DataFrame(log, columns=columns).to_csv(
        out / "distance_orders.csv.gz",
        index=False,
        compression={"method": "gzip", "mtime": 0},
    )
    # Keep all generated action fields but remove the learned formula.
    ai = pd.read_csv("../quant-ai/a2/results/anchor/results.csv")
    m = M["BTC"]
    f = m.f
    ss, aa = __import__("program").conditions(f)
    from program import choices

    compare = []
    for r in ai.itertuples():
        mask = (
            (f.trend < -2)
            & (f.lag24 > 1.5)
            & ss[choices[0].index(r.state)]
            & aa[choices[1].index(r.area)]
        )
        book = choose(
            m.plans(
                mask,
                hold=r.hold,
                wait=r.wait,
                depth=r.depth,
                exit=r.exit,
                delay=1 if r.bp == 5 else 5,
                bp=r.bp,
            )
        )
        compare.append(
            dict(
                name=r.name,
                method=r.method,
                bp=r.bp,
                generated=r.r12,
                without_formula=evaluate(book, m)[0]["r12"],
            )
        )
    pd.DataFrame(compare).to_csv(out / "veto.csv", index=False)


if __name__ == "__main__":
    run()
