import numpy as np, pandas as pd
from actions import ACTIONS, build
from init import load_data
from locked import plans, signals
from learn import learn
from memory4 import memories
from dataclasses import replace


def generate():
    d, P = load_data()
    N = len(P["BTC"]) // 60
    f = {a: t.tail(N).reset_index(drop=True) for a, t in d.items()}
    lib = {}
    # Use immutable A3 score traces, already verified for strict maturity, never its outcomes.
    for static in [True, False]:
        libs = []
        for phase in ["history", "evaluation"]:
            l = pd.read_csv(f"a3/results/{phase}_cards_{static}.csv")
            for key in ("safe", "decay"):
                j = l[key + "_latest"].dropna()
                assert (j + 27 < l.full_index[j.index]).all()
                if static:
                    assert j.max() + 27 < l.full_index.iat[0]
            libs.append(l)
        lib[static] = pd.concat(libs, ignore_index=True)
    masks = signals(f, lib[False])
    book = {
        k: plans(k, masks[k], f, P, 1, 5) for k in ["B2", "E1", "E2", "E7", "S3", "S4"]
    }
    sol = f["SOL"]
    pool = plans("S3", sol.zone & (sol.wick > 0.5), f, P, 1, 5)

    def rename(k, ps):
        book[k] = [replace(p, key=k) for p in ps]

    rename("S_none", pool)
    for k in ["S3", "S4"]:
        rename(k + "_static", plans(k, signals(f, lib[True])[k], f, P, 1, 5))
    start = len(d["SOL"]) - N
    # Permanent pre-2024 memory. Direction scores recomputed only where needed.
    sets = memories(d["SOL"], start, pool)
    assert sets["dynamic"] == {p.s for p in book["S3"]}
    for k, ts in sets.items():
        rename("S_" + k, [p for p in pool if p.s in ts])
    from frozen_cards import cards

    dec = cards(d["SOL"], start, True).decay
    rename(
        "S4_permanent", [p for p in book["S_static"] if dec.iat[p.s // 60 - 1] > 0.52]
    )
    for a, key in [("BTC", "B2"), ("ETH", "E1")]:
        X, Y, t, g = build(a, d[a], P[a])
        active = np.flatnonzero(t.s >= 0)
        for j, k in enumerate(ACTIONS[1:], 1):
            rename(a[0] + "_" + k, [g[i][j] for i in active])
        for k, stream in learn(a, X, Y, t, g).items():
            book[a[0] + "_" + k] = stream

        def identity(ps):
            return [(p.s, p.j, p.end, p.p, p.sell) for p in ps]

        assert identity(book[key]) == identity(book[a[0] + "_base"])
    return book, P, f


if __name__ == "__main__":
    import pickle

    book, P, f = generate()
    with open("cache/a4/streams.pkl", "wb") as fp:
        pickle.dump((book, P, f), fp)
    print(len(book))
