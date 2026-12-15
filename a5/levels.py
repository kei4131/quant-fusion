from common import *

base = W / "Detect_support_and_resistance_levels"
sys.path[:0] = [str(base), str(W / "quant-math/src")]
from src.srlab.data import to_symbol, _split_bucket
from src.srlab.adjust import apply_factor
from src.srlab.base import Level, annotate
from src.srlab.walkforward import run_walkforward
from src.srlab.detectors import (
    V3Fusion,
    FixedPlacebo,
    ShiftPlacebo,
    V1Density,
    V2Fusion,
)
from src.srlab.probability import ProbabilityModels, features_from_frame, train_model
from src.srlab import leakage
from zones import measure
from scipy.special import expit
from sklearn.metrics import roc_auc_score

models = ProbabilityModels(str(base / "data/prob_models.json"))
assert models.ok


class Areas:
    # Map the one-bar tests to explicit support bands for the 40-bar task.
    def __init__(self, name, d):
        self.name = name
        h, l, c, v = (d[k] for k in "hlcv")
        f = measure(d)
        w = 0.35 * f.atr
        w1 = f.atr * (0.35 + 0.15 * f.risk.clip(-1, 1))
        idx = v.rolling(72).apply(np.argmax, raw=True).fillna(0).astype(int)
        node = pd.Series(
            ((h + l + c) / 3).values[np.maximum(0, np.arange(len(c)) - 71 + idx)]
        )
        pivot = l.shift(3).where(l.shift(3) == l.rolling(7).min()).ffill()
        hi = h.shift().rolling(72).max()
        fields = [
            (l.rolling(48).min(), w, 0),
            (l.rolling(168).min(), w, 0),
            (node, w, 1),
        ]
        if name != "A0":
            fields += [
                (level, w1, group)
                for group, level in [
                    (0, l.rolling(24).min()),
                    (0, l.rolling(96).min()),
                    (0, l.rolling(48).min()),
                    (1, c.rolling(48).median()),
                    (1, (v * c).rolling(72).sum() / v.rolling(72).sum()),
                    (2, pivot),
                    (2, hi.where(c > hi).ffill(limit=72)),
                ]
            ]
        self.fields = [(s.values, w.values, g) for s, w, g in fields]

    def detect(self, ctx):
        i = ctx.t
        lv = [
            (s[i], w[i], g)
            for s, w, g in self.fields
            if np.isfinite(s[i]) and s[i] + w[i] < ctx.price
        ]
        z = []
        for x, w, g in lv:
            if self.name == "A2" and not any(
                q != g and abs(x - y) <= w + r for y, r, q in lv
            ):
                continue
            if not any(abs(k.center - x) < 1e-10 for k in z):
                z.append(Level(x, x - w, x + w, -abs(x - ctx.price), "support"))
        return annotate(z, ctx.price, ctx.atr)


def stocks():
    fac = pd.read_parquet(base / "data/adj_factors.parquet")
    syms = []
    for c, g in pd.read_csv(R / "stocks.csv", dtype={"code": str}).groupby("code"):
        if not (g.rows > 0).all():
            continue
        rows = []
        for r in g.itertuples():
            p = K / f"sz{c}_{r.year}.json"
            assert sha(p) == r.sha256
            rows += json.loads(p.read_bytes())
        d = pd.DataFrame(rows, columns="date open close high low volume".split())
        d.date = pd.to_datetime(d.date)
        d = d.astype({k: float for k in d.columns[1:]})
        assert (
            d.date.is_monotonic_increasing
            and d.date.is_unique
            and d.date.max() < pd.Timestamp("2026")
        )
        d = d[
            (d.volume > 0)
            & (d.low <= d[["open", "close"]].min(axis=1))
            & (d.high >= d[["open", "close"]].max(axis=1))
        ]
        d = apply_factor(d, fac[fac.code == c])
        if len(d) > 800:
            syms.append(to_symbol(c, d))
    return syms


def run():
    frames = []
    v3 = V3Fusion()
    core = [v3, FixedPlacebo(), ShiftPlacebo(base=v3)]
    syms = stocks()
    assert all(
        [
            leakage.test_pivot_causality(syms[0]),
            leakage.test_no_future_dependence(syms[0]),
            leakage.test_volume_conservation(syms[0]),
            leakage.test_label_direction(),
        ]
    )
    x = run_walkforward(syms, core + [V1Density(window=40, n_zones=6), V2Fusion()])[
        "levels"
    ]
    x = x[x.date >= "2019"].copy()
    x["tf"] = "stockD"
    x["sample"] = np.where(x.code.map(_split_bucket) < 5, "fit", "test")
    frames.append(x)
    for m in (60, 240, 1440):
        for a in coins:
            d = bars(a, m).rename(columns={"tick_volume": "volume"})
            d["date"] = pd.to_datetime(d.time, unit="s")
            d.attrs["tick_base"] = 0.01
            det = core.copy()
            if m == 60:
                raw = d.copy()
                raw.columns = list("xohlcvt")
                det.extend([Areas(k, raw) for k in ["A0", "A1", "A2"]])
                f = measure(raw)
                cfg = json.loads((W / "quant-math/results/logit.json").read_text())[a]
                prob = expit(
                    f[cfg["features"]].values.astype(float) @ np.array(cfg["coef"][0])
                    + cfg["intercept"][0]
                )
            x = run_walkforward([to_symbol(a, d)], det)["levels"]
            x = x[x.t + 51 < len(d)].copy()
            x["sample"] = np.where(
                x.date >= "2026",
                "test",
                np.where(x.t + 51 < (d.date < "2026").sum(), "fit", "boundary"),
            )
            if m == 60:
                # Frozen A0 predicts up after contact, distinct from hold.
                idx = x.t + x.touch_bar
                ok = x.touched & (idx + 12 < len(d)) & (x.kind == "support")
                j = idx[ok].astype(int).values
                x.loc[ok, "p_up"] = prob[j]
                x.loc[ok, "up"] = 1.0 * (raw.c.values[j + 12] > raw.o.values[j + 1])
            x["tf"] = str(m)
            frames.append(x)
    f = pd.concat(frames, ignore_index=True)
    f.to_pickle(K / "levels.pkl")


if __name__ == "__main__":
    run()
