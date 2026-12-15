from pathlib import Path
import hashlib, json, sys
import numpy as np, pandas as pd

W = Path.cwd().parent
R = Path("a5/results")
K = Path("cache/a5")
K.mkdir(exist_ok=True, parents=True)
coins = ["BTC", "ETH", "SOL"]
end = pd.Timestamp("2026-12-15 03:00")


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def write(name, x):
    (R / name).write_text(
        json.dumps(x, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    )


def bars(a, m=60):
    return pd.read_parquet(K / f"{a}{m}.parquet")


def trader(a):
    sys.path.insert(0, str(W / "Self-Evolving_Trader"))
    from sim import config as C, data as D

    C.M15_PATH = K / f"{a}15.parquet"
    C.H1_PATH = K / f"{a}60.parquet"
    D.load_m15.cache_clear()
    D.load_h1.cache_clear()
    return D.load_m15()


def storage(path):
    from sim import config as C

    C.CARDS_DIR = path / "cards"
    C.COMPRESSED_OUT_DIR = C.CARDS_DIR / "compressed_out"
    C.COMPRESS_LOG = C.CARDS_DIR / "_compress_log.jsonl"
    C.EPISODES_DIR = path / "episodes"
    C.EPISODES_CSV = path / "episodes.csv"
    for p in [C.CARDS_DIR, C.EPISODES_DIR]:
        p.mkdir(exist_ok=True, parents=True)


if __name__ == "__main__":
    import subprocess

    for file in ["a3/SHA256SUMS", "a4/SHA256SUMS"]:
        subprocess.run(["sha256sum", "--quiet", "-c", file], check=True)
    assert (
        Path("cache/a4/snapshot/data.csv").read_bytes()
        == Path("a3/results/data.csv").read_bytes()
    )
    manifest = {}
    for a in coins:
        paths = (
            sorted(Path("cache/a1").glob(a + "USDT-1m*.zip"))
            + sorted(Path("cache/a3").glob(a + "USDT-1m*.zip"))
            + list(Path("cache/a3").glob(a + "-1m*.json"))
        )
        chunks = []
        for p in paths:
            d = (
                pd.read_csv(p, header=None, usecols=range(6))
                if p.suffix == ".zip"
                else pd.DataFrame(json.loads(p.read_bytes())).iloc[:, :6]
            )
            d.columns = "time open high low close tick_volume".split()
            d.time = d.time // (10**6 if d.time.iat[0] > 1e14 else 1000)
            chunks.append(d.astype({c: float for c in d.columns[1:]}))
        f = pd.concat(chunks, ignore_index=True)
        assert np.array_equal(
            f.time,
            pd.date_range("2024", end, inclusive="left", freq="min").asi8 // 10**9,
        )
        assert np.array_equal(
            f.values[:, 1:5],
            np.concatenate(
                [np.load(x + "/" + a + ".npy") for x in ["cache", "cache/a3"]]
            ),
        )
        for m in [15, 60, 240, 1440]:
            g = (
                f.groupby(f.index // m)
                .agg(
                    dict(
                        time="first",
                        open="first",
                        high="max",
                        low="min",
                        close="last",
                        tick_volume="sum",
                    )
                )
                .iloc[: len(f) // m]
            )
            g.to_parquet(K / f"{a}{m}.parquet", index=False)
            manifest[a + str(m)] = [
                len(g),
                hashlib.sha256(g.values.astype("<f8").tobytes()).hexdigest(),
            ]
    write("data.json", manifest)
