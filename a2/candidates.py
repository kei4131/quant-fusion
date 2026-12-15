from study import *
from program import signal


def universe():
    M = {}
    for a in ["BTC", "ETH", "SOL"]:
        m = M[a] = Market(a)
        values = pd.read_csv(root / (a + "_values.csv"))
        m.value = values.value.to_numpy()
        m.expiry = values.expiry.to_numpy()
        if a == "SOL":
            m.cards = (
                pd.read_csv("../quant-ai/a2/results/mature.csv")
                .set_index("idx")
                .reindex(m.full.index)
                .iloc[-len(m.f) :]
                .reset_index(drop=True)
            )
    return M


def specs(M):
    result = {}

    def add(key, a, mask, **options):
        result[key] = (M[a], mask, options)

    E, B, S = [masks(M[k]) for k in ["ETH", "BTC", "SOL"]]
    for key, state, mode, depth, wait in [
        ("E1", "union", "fixed", 0.35, 3),
        ("E2", "slow", "fixed", 0.25, 1),
        ("E3", "both", "value", 0.5, 3),
        ("E4", "distinct", "fixed", 0.35, 3),
        ("E5", "union", "split", 0.35, 3),
        ("E6", "both", "fallback", 0.5, 3),
    ]:
        add(key, "ETH", E[state], mode=mode, depth=depth, wait=wait, exit="vol")
    add("E7", "ETH", experts(M["ETH"].f)["shock"])
    for key, state, dep, w, h, ex in [
        ("B1", "base", 0.5, 3, 24, "time"),
        ("B2", "base", 0.75, 1, 24, "time"),
        ("B3", "fall", 0.5, 3, 24, "vol"),
        ("B4", "ratio", 0.5, 3, 24, "time"),
        ("B5", "combined", 0.5, 3, 24, "time"),
        ("B6", "base", 0.5, 3, 48, "time"),
    ]:
        add(key, "BTC", B[state], depth=dep, wait=w, hold=h, exit=ex)
    d = M["BTC"].full
    ai = pd.read_csv("../quant-ai/a2/results/anchor/results.csv")
    r = ai[ai.name == "pg_4138_5"].iloc[0]
    ok = signal(d, r.formula, r.cut, r.state, r.area)
    for key, mask in [("B7", ok), ("B8", d.pos < 0), ("B9", d.lag24.notna())]:
        add(
            key,
            "BTC",
            B["base"] & mask.to_numpy()[-len(B["base"]) :],
            depth=0.75,
            hold=12,
        )
    cards = M["SOL"].cards
    add("S1", "SOL", S["old"])
    add("S2", "SOL", S["long"] & (cards["tail"] > 0.1))
    add("S3", "SOL", S["flush"] & (cards.safe > 0), hold=36)
    add("S4", "SOL", S["old"] & (cards.safe > 0), hold=36)
    add("S5", "SOL", S["flush"] & (cards.compressed > 0), hold=36)
    add("S6", "SOL", S["long"] & (cards.stateTail > 0.1))
    return result


def build(spec, delay, bp):
    return spec[0].plans(spec[1], **spec[2], delay=delay, bp=bp)


def run():
    M = universe()
    programs = specs(M)
    rows = []
    logs = []
    curves = {}
    stress = []
    for key, spec in programs.items():
        m, mask, kw = spec
        for delay, bp in [(1, 5), (5, 10), (15, 20)]:
            book = choose(build(spec, delay, bp))
            stats, nav = evaluate(book, m, True)
            name = f"{key}_{delay}_{bp}"
            rows.append(dict(name=name, **stats))
            curves[name] = nav[1439::1440]
            logs.extend(ledger(name, book))
        if key in ["B2", "E2", "S3", "S4", "S5", "B7", "E7"]:
            for dep, hold, w in product([-0.1, 0, 0.1], [-6, 0, 6], [1, 2, 3]):
                opts = dict(
                    kw,
                    depth=kw.get("depth", 0.5) + dep,
                    hold=kw.get("hold", 24) + hold,
                    wait=w,
                )
                book = choose(m.plans(mask, **opts, delay=5, bp=10))
                stress.append(dict(key=key, **opts, **evaluate(book, m)[0]))
    pd.DataFrame(rows).to_csv(out / "candidates.csv", index=False)
    pd.DataFrame(stress).to_csv(out / "neighbors.csv", index=False)
    pd.DataFrame(curves, index=pd.date_range("2024-01-01", "2025-12-31")).to_csv(
        out / "daily.csv"
    )
    pd.DataFrame(logs, columns=columns).to_csv(
        out / "orders.csv.gz", index=False, compression={"method": "gzip", "mtime": 0}
    )


if __name__ == "__main__":
    run()
