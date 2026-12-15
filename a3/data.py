"""Binance public spot archives + bounded UTC klines for the unfinished archive day."""

from concurrent.futures import ThreadPoolExecutor
import hashlib, io, json, time, zipfile
import pandas as pd, numpy as np
from pathlib import Path
from urllib.request import urlopen
from urllib.parse import urlencode
from datetime import datetime, timezone

folder = Path("cache/a3")
folder.mkdir(exist_ok=True)
output = Path("a3/results")
assets = ["BTC", "ETH", "SOL"]
start = pd.Timestamp("2026-01-01")
stamp = output / "asof.json"
if stamp.exists():
    asof = json.loads(stamp.read_text())
else:
    now = pd.Timestamp.now(tz="UTC").tz_localize(None)
    asof = dict(
        acquired_utc=str(now),
        exclusive=str(min(now.floor("h"), pd.Timestamp("2027-01-01"))),
    )
    stamp.write_text(json.dumps(asof, indent=2))
end = pd.Timestamp(asof["exclusive"])
assert start < end <= pd.Timestamp.now(tz="UTC").tz_localize(None).floor("h")
records = []
errors = []


def fetch(url, name):
    f = folder / name
    if not f.exists():
        for attempt in range(3):
            try:
                raw = urlopen(url, timeout=30).read()
                if name.endswith("zip"):
                    assert zipfile.is_zipfile(io.BytesIO(raw))
                else:
                    assert isinstance(json.loads(raw), list)
                f.write_bytes(raw)
                break
            except Exception as exc:
                if attempt == 2:
                    errors.append([url, str(exc)])
                    return None
                time.sleep(0.5)
    raw = f.read_bytes()
    if name.endswith("zip"):
        d = pd.read_csv(f, header=None, usecols=range(6))
    else:
        d = pd.DataFrame(json.loads(raw)).iloc[:, :6]
    if not len(d):
        return None
    d.columns = list("tohlcv")
    d.t = pd.to_datetime(d.t, unit="us" if d.t.iat[0] > 1e14 else "ms")
    d = d.astype({k: float for k in "ohlcv"})
    records.append(
        [name, url, hashlib.sha256(raw).hexdigest(), len(d), d.t.min(), d.t.max()]
    )
    return d


def archive(task):
    a, it, ts, period = task
    date = ts.strftime("%Y-%m" if period == "monthly" else "%Y-%m-%d")
    name = f"{a}USDT-{it}-{date}.zip"
    return fetch(
        f"https://data.binance.vision/data/spot/{period}/klines/{a}USDT/{it}/" + name,
        name,
    )


def rest(a, it, t, stop):
    args = urlencode(
        dict(
            symbol=a + "USDT",
            interval=it,
            startTime=int(t.value // 1000000),
            endTime=int(stop.value // 1000000) - 1,
            limit=1000,
        )
    )
    name = f"{a}-{it}-{t.value}-{stop.value}.json"
    for host in ["data-api.binance.vision", "api.binance.com"]:
        d = fetch("https://" + host + "/api/v3/klines?" + args, name)
        if d is not None:
            return d
    return None


def tasks():
    for a in assets:
        for it in ["1h", "1m"]:
            for ts in pd.date_range(start, end - pd.Timedelta(hours=1), freq="MS"):
                if ts + pd.offsets.MonthBegin() <= end:
                    yield a, it, ts, "monthly"
                else:
                    for day in pd.date_range(
                        ts, end.floor("D"), freq="D", inclusive="left"
                    ):
                        if day < end.floor("D"):
                            yield a, it, day, "daily"


def combine(pieces, idx):
    d = pd.concat(pieces, ignore_index=True).sort_values("t")
    assert d.t.is_unique and d.t.isin(idx).all()
    return d.set_index("t").reindex(idx)


if __name__ == "__main__":
    jobs = list(tasks())
    parts = {(a, i): [] for a in assets for i in ["1h", "1m"]}
    with ThreadPoolExecutor(8) as pool:
        for (a, it, ts, period), d in zip(jobs, pool.map(archive, jobs)):
            if d is not None:
                parts[a, it].append(d)
    print("archives", len(records), errors[:3], flush=True)
    data = {}
    quality = []
    common = end
    for a in assets:
        for it, step in [
            ("1m", pd.Timedelta(minutes=1)),
            ("1h", pd.Timedelta(hours=1)),
        ]:
            idx = pd.date_range(start, end, freq=step, inclusive="left")
            d = combine(parts[a, it], idx)
            gaps = idx[d.c.isna()]
            missing = len(gaps)
            print(a, it, missing, flush=True)
            while len(gaps):
                t = gaps[0]
                stop = min(end, t + 1000 * step)
                patch = rest(a, it, t, stop)
                if patch is None:
                    break
                d.update(patch.set_index("t").reindex(gaps))
                remaining = idx[d.c.isna()]
                if len(remaining) == len(gaps):
                    break
                gaps = remaining
            if len(gaps):
                common = min(common, gaps[0].floor("h"))
            quality.append([a, it, len(idx), missing, len(gaps), d.last_valid_index()])
            data[a, it] = d
    assert common > start
    for a in assets:
        mins = data[a, "1m"].loc[lambda v: v.index < common]
        hour = data[a, "1h"].loc[lambda v: v.index < common]
        assert not mins.isna().any().any() and not hour.isna().any().any()
        assert (
            (mins.l > 0).all()
            and (mins.l <= mins[["c", "o"]].min(axis=1)).all()
            and (mins.h >= mins[["c", "o"]].max(axis=1)).all()
        )
        m = mins[list("ohlc")].to_numpy()
        h = m.reshape(-1, 60, 4)
        diff = (
            np.c_[h[:, 0, 0], h[:, :, 1].max(1), h[:, :, 2].min(1), h[:, -1, 3]]
            - hour[list("ohlc")].to_numpy()
        )
        print(a, len(mins), len(hour), abs(diff).max(), common, flush=True)
        assert np.allclose(diff, 0, atol=1e-8)
        np.save(folder / (a + ".npy"), m)
        hour.rename_axis("t").reset_index().to_pickle(folder / (a + ".pkl"))
    pd.DataFrame(
        sorted(records), columns="file source sha256 rows first last".split()
    ).to_csv(output / "data.csv", index=False)
    pd.DataFrame(
        quality,
        columns="asset interval expected archive_missing final_missing last_open".split(),
    ).to_csv(output / "coverage.csv", index=False)
    (output / "errors.json").write_text(json.dumps(errors, indent=2))
