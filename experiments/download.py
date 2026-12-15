from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import urlopen
import hashlib, zipfile, time

root = Path("cache")
root.mkdir(exist_ok=True)


def get(name):
    target = root / name
    url = (
        "https://data.binance.vision/data/spot/monthly/klines/"
        + name.split("-")[0]
        + "/1h/"
        + name
    )
    for attempt in range(3):
        try:
            if not target.exists():
                data = urlopen(url, timeout=18).read()
                assert zipfile.is_zipfile(__import__("io").BytesIO(data))
                target.write_bytes(data)
            return hashlib.sha256(target.read_bytes()).hexdigest() + "  " + name
        except Exception as e:
            time.sleep(1)
    print("missing", name, flush=True)
    return ""


names = [
    f"{a}USDT-1h-{y}-{m:02}.zip"
    for a in ["BTC", "ETH", "SOL"]
    for y in range(2021, 2026)
    for m in range(1, 13)
]
with ThreadPoolExecutor(10) as pool:
    lines = list(pool.map(get, names))
assert all(lines)
dest = Path("results/sha256.txt")
s = "\n".join(lines) + "\n"
if dest.exists():
    assert dest.read_text() == s
else:
    dest.write_text(s)
