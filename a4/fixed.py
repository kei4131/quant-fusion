"""Hold decision family and threshold constant. Compare fixed and refitted parameters."""

from actions import enrich, FEATURES, out as mathroot
from learn import root
from economy import out, evaluate
from scipy.special import expit
from dataclasses import replace
import numpy as np, pandas as pd, pickle

with open("cache/a4/streams.pkl", "rb") as fp:
    book, P, f = pickle.load(fp)
for a, k in [("BTC", "B2"), ("ETH", "E1")]:
    # Recompute features on full history to avoid cold windows at 2024 boundary
    from frozen_features import extend

    d = extend(a, pd.read_pickle("cache/a3/" + a + ".pkl"))
    enrich(d)
    X = d.tail(len(f[a]))[FEATURES].to_numpy(float)
    s = np.array([p.s for p in book[k]])
    X = X[s // 60 - 1]
    z = pd.read_csv(mathroot / (a + "_events.csv.gz")).query("s>=0")
    assert np.array_equal(s, z.s)
    q = (pd.Timestamp("2024") + pd.to_timedelta(s, unit="m")).to_period("Q").astype(str)
    weights = np.load(root / (a + "_weights.npz"))

    def value(tag):
        mean, scale = weights[tag + "_expand_scale"]
        x = np.c_[((X - mean) / scale).clip(-5, 5), np.ones(len(X))]
        return expit(x @ weights[tag + "_expand_fill"]) * (
            x @ weights[tag + "_expand_post"]
        )

    first = value("2024Q1")
    rolling = np.zeros(len(s))
    for tag in np.unique(q):
        rolling[q == tag] = value(tag)[q == tag]
    assert np.allclose(rolling, z.phit * z.post)
    for name, arr in [
        ("old", first),
        ("new", rolling),
        ("blend", (first + rolling) / 2),
    ]:
        key = k[0] + "_" + name
        book[key] = [replace(p, key=key) for p, v in zip(book[k], arr) if v > 12]
t = []
orders = []
daily = {}
for m in ["old", "new", "blend"]:
    A = "B_" + m
    B = "E_" + m
    for tag, keys in [
        (A, [A]),
        (B, [B]),
        ("both_" + m, [B, A, "S3"]),
        ("test_" + m, ["E_retest", A, "S3"]),
    ]:
        seq = sorted(
            [(p, 0.5 if len(keys) > 1 else 1, 0, k) for k in keys for p in book[k]],
            key=lambda z: z[0].s,
        )
        r, g, w = evaluate(tag, seq, P)
        t.extend(r)
        orders.append(g)
        daily[tag] = w
pd.DataFrame(t).to_csv(out / "refits.csv", index=False)
pd.concat(orders).to_csv(
    out / "refit_orders.csv.gz", index=False, compression={"method": "gzip", "mtime": 0}
)
pd.DataFrame(daily, index=pd.date_range("2024", periods=len(w), freq="D")).to_csv(
    out / "refit_daily.csv"
)
