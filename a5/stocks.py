from common import *
from concurrent.futures import ThreadPoolExecutor
from urllib.request import urlopen
from time import sleep

base = W / "Detect_support_and_resistance_levels"
sys.path.insert(0, str(base))
from src.srlab.data import _split_bucket

fac = pd.read_parquet(base / "data/adj_factors.parquet")
pool = sorted(set(c for c in fac.code if c.startswith(("00", "60", "30"))))
chosen = [
    c
    for b in [True, False]
    for c in [k for k in pool if (_split_bucket(k) < 5) == b][:12]
]
print(chosen)


def download(pair):
    c, y = pair
    s = ("sh" if c.startswith("6") else "sz") + c
    url = f"https://web.ifzq.gtimg.cn/appstock/app/fqkline/get?param={s},day,{y}-01-01,{y+1}-12-31,640,"
    f = K / f"{s}_{y}.json"
    for attempt in range(3):
        try:
            if not f.exists():
                raw = urlopen(url, timeout=18).read()
                v = json.loads(raw)["data"][s].get("day", [])
                f.write_text(json.dumps([r[:6] for r in v], separators=(",", ":")))
            return [c, y, url, sha(f), len(json.loads(f.read_text()))]
        except Exception as e:
            print(c, y, str(e))
            sleep(1 + attempt)
    return [c, y, url, "missing", 0]


with ThreadPoolExecutor(4) as ex:
    df = pd.DataFrame(
        ex.map(download, [(c, y) for c in chosen for y in range(2018, 2026, 2)]),
        columns=["code", "year", "url", "sha256", "rows"],
    )
print(df.groupby("code").rows.sum())
df.to_csv(R / "stocks.csv", index=False)
