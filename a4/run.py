import pickle, numpy as np, pandas as pd
from gates import estimate, route, core, expanded
from economy import evaluate, out, run, T
from dataclasses import replace
from concurrent.futures import ProcessPoolExecutor


def build():
    global book, P, f, models, h
    with open("cache/a4/streams.pkl", "rb") as fp:
        book, P, f = pickle.load(fp)
    h = estimate(book, f)

    def simple(keys, cap):
        return sorted(
            [(p, cap, 0, k) for k in keys for p in book[k]], key=lambda r: r[0].s
        )

    models = {k: (simple([k], 1), False) for k in book}
    models.update(
        F1=(simple(["E2", "B2", "S4"], 1), True),
        F2=(simple(core, 0.5), False),
        F3=(simple(expanded[:4], 0.5), False),
        thirds=(simple(core, 1), True),
        cash=([], False),
    )
    for name, keys in [
        ("core", core),
        ("wide", expanded),
        ("learn", ["E_expand", "B_expand", "S3"]),
    ]:
        for mode in [
            "always",
            "rolling",
            "bayes",
            "change",
            "state",
            "continuous",
            "select",
            "risk",
        ]:
            models[name + "_" + mode] = route(keys, mode, book, h), False
    for method in [
        "fixed",
        "rolling",
        "expand",
        "mlp",
        "ucb",
        "confirm",
        "mix",
        "joint",
        "recovery",
        "protect",
    ]:
        models["action_" + method] = (
            simple(["E_" + method, "B_" + method, "S3"], 0.5),
            False,
        )
    return models


def worker(name):
    return evaluate(name, models[name][0], P, models[name][1])


def check():
    result = []
    for phase, a, b in [("history", 0, 1052640), ("evaluation", 1052640, T)]:
        ref = pd.read_csv("a3/results/" + phase + "_metrics.csv", index_col=0)
        for k in "F1 F2 F3 E1 E2 E7 B2 S3 S4 S3_static S4_static".split():
            seq, fixed = models[k]
            # For exact split replay drop only decisions outside the separate A3 account window.
            sub = [r for r in seq if a <= r[0].s < b and r[0].s > a]
            assert not any(r[0].end > b for r in sub)
            for fee in (0, 5, 12, 20):
                val = run(sub, fee, fixed)
                old = ref.loc[k + "_normal", "r" + str(fee)]
                result.append([phase, k, fee, old, val])
                assert np.isclose(val, old), result[-1]
    pd.DataFrame(result, columns=["phase", "model", "fee", "A3", "replay"]).to_csv(
        out / "controls.csv", index=False
    )


if __name__ == "__main__":
    build()
    check()
    records = []
    orders = []
    daily = {}
    with ProcessPoolExecutor(3) as pool:
        for name, (r, g, d) in zip(models, pool.map(worker, models)):
            records.extend(r)
            if len(g):
                orders.append(g)
            daily[name] = d
            print(name, *[round(z["r12"] * 100, 2) for z in r[-3:]], flush=True)
    m = pd.DataFrame(records)
    m["delta_F2"] = m.r12 - m.period.map(m[m.model == "F2"].set_index("period").r12)
    m["delta_thirds"] = m.r12 - m.period.map(
        m[m.model == "thirds"].set_index("period").r12
    )
    m.to_csv(out / "metrics.csv", index=False)
    ret = m.pivot(index="model", columns="period", values="r12")
    q = ret.filter(regex="Q")
    ret["worst_q"] = q.min(axis=1)
    ret["worst_period"] = q.idxmin(axis=1)
    ret.to_csv(out / "periods.csv")
    pd.concat(orders).to_csv(
        out / "orders.csv.gz", index=False, compression={"method": "gzip", "mtime": 0}
    )
    pd.DataFrame(daily, index=pd.date_range("2024", periods=len(d), freq="D")).to_csv(
        out / "daily.csv"
    )
