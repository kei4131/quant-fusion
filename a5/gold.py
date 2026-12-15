from trader import *
from concurrent.futures import ThreadPoolExecutor
from urllib.request import urlopen

base = "https://huggingface.co/datasets/Snail000/Tickmill-XAUUSD-Ticks/resolve/cf9077d9ceb90d5bdd52422d739b2c5b6d716930/ticks/XAUUSD_"
urls = {}


def fetch(x):
    f, url = x
    for k in range(3):
        try:
            if not f.exists():
                f.write_bytes(urlopen(url, timeout=90).read())
            return sha(f)
        except Exception:
            if k == 2:
                raise


def prepare():
    for day in pd.bdate_range("2025-06-02", "2025-06-30"):
        s = day.strftime("%Y%m%d") + ".parquet"
        urls[K / s] = base + s
    urls[K / "xau.csv.gz"] = (
        "https://huggingface.co/datasets/emjeh/xauusddatam5/resolve/6d40ac5d0e3484a329e28dc6f3f8928462704ae1/XAU_5m_data.csv.gz"
    )
    with ThreadPoolExecutor(4) as ex:
        hashes = list(ex.map(fetch, urls.items()))
    write("gold_inputs.json", dict(zip(urls.values(), hashes)))
    t = pd.concat(
        [
            pd.read_parquet(p, columns=["time_msc", "bid", "ask"])
            for p in urls
            if p.suffix == ".parquet"
        ],
        ignore_index=True,
    ).sort_values("time_msc")
    t.columns = ["ms", "bid_p", "ask_p"]
    assert (t.bid_p > 0).all()
    b = t.set_index(pd.to_datetime(t.ms, unit="ms")).bid_p
    t[["bid_p", "ask_p"]] *= 100
    t.to_parquet(K / "XAUUSD_202506.parquet", index=False)
    for m in [15, 60]:
        g = b.resample(f"{m}min")
        d = g.ohlc().dropna()
        d["tick_volume"] = g.count()
        d["time"] = d.index.asi8 // 10**9
        d.to_parquet(K / f"TICK{m}.parquet", index=False)
    z = pd.read_csv(K / "xau.csv.gz", sep=";")
    z.index = pd.to_datetime(z.Date, format="%Y.%m.%d %H:%M")
    z = z.loc["2023":].sort_index()
    z.columns = z.columns.str.lower()
    assert z.index.is_unique
    for m in [15, 60]:
        d = (
            z.resample(f"{m}min")
            .agg(dict(open="first", high="max", low="min", close="last", volume="sum"))
            .dropna()
        )
        d["time"] = d.index.asi8 // 10**9
        d.rename(columns={"volume": "tick_volume"}).to_parquet(
            K / f"GOLD{m}.parquet", index=False
        )
    print(len(t), b.index.min(), b.index.max())


def test():
    from sim import data as D

    out = []
    for a in ["TICK", "GOLD"]:
        d = trader(a)
        for ticks in ([True, False] if a == "TICK" else [False]):
            config.TICK_DIR = K if ticks else K / "absent"
            D._load_tick_month.cache_clear()
            rng = random.Random(42)
            for i in range(200):
                ep = engine.run_episode(d, DummyDecider(rng), f"ep_{i:04d}", rng)
                fi = next(
                    (
                        s
                        for s in ep.steps
                        if s.get("decision", {}).get("action") == "filled"
                    ),
                    None,
                )
                gross = fee = None
                if fi:
                    p = fi["position"]
                    risk = p["initial_risk"] / p["entry"]
                    gross = risk * ep.gross_R
                    fee = (2 + gross * (1 if p["side"] == "buy" else -1)) * 1e-4
                out.append(
                    dict(
                        src=a,
                        tick=ticks,
                        i=i,
                        start=ep.start_index,
                        outcome=ep.outcome,
                        R=ep.result_R,
                        gross=gross,
                        fee_unit=fee,
                    )
                )
    pd.DataFrame(out).to_csv(R / "gold.csv", index=False)


if __name__ == "__main__":
    prepare()
    test()
