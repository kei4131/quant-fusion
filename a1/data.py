import io, zipfile, hashlib, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import urlopen


def fetch(path):
    dest = Path("cache/a1") / path.split("/")[-1]
    for i in range(4):
        try:
            if not dest.exists():
                raw = urlopen(
                    "https://data.binance.vision/data/" + path, timeout=35
                ).read()
                assert zipfile.is_zipfile(io.BytesIO(raw))
                dest.write_bytes(raw)
            return hashlib.sha256(dest.read_bytes()).hexdigest() + "  " + path
        except Exception as e:
            print(path, e, flush=True)
            time.sleep(i + 1)
    raise ValueError(path)


if __name__ == "__main__":
    Path("cache/a1").mkdir(exist_ok=True)
    paths = []
    for y in [2024, 2025]:
        for m in range(1, 13):
            suffix = f"{y}-{m:02}.zip"
            for a in ["ETHUSDT", "BTCUSDT", "SOLUSDT"]:
                paths.append(f"spot/monthly/klines/{a}/1m/{a}-1m-" + suffix)
            paths.extend(
                [
                    "futures/um/monthly/klines/BTCUSDT/1h/BTCUSDT-1h-" + suffix,
                    "futures/um/monthly/fundingRate/BTCUSDT/BTCUSDT-fundingRate-"
                    + suffix,
                ]
            )
    with ThreadPoolExecutor(8) as pool:
        content = "\n".join(pool.map(fetch, paths)) + "\n"
    dest = Path("a1/results/sources.txt")
    if dest.exists():
        assert dest.read_text() == content
    else:
        dest.write_text(content)
