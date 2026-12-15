"""Truncation audit and paired resampling. No training or parameter selection."""

from levels import *
from scipy.stats import rankdata


def causal():
    rows = []
    for m in [60, 240, 1440]:
        for a in coins:
            d = bars(a, m).rename(columns={"tick_volume": "volume"})
            d["date"] = pd.to_datetime(d.time, unit="s")
            d.attrs["tick_base"] = 0.01
            full = to_symbol(a, d)
            piv = leakage.zigzag(full.high, full.low, full.atr, 2.0)
            for t in np.linspace(320, len(d) - 52, 16, dtype=int):
                lhs = V3Fusion().detect(leakage._ctx(full, t, piv))
                rhs = V3Fusion().detect(leakage._ctx(to_symbol(a, d.iloc[: t + 1]), t))
                rows.append(
                    dict(
                        asset=a,
                        minutes=m,
                        index=t,
                        levels=len(lhs),
                        same=repr(lhs) == repr(rhs),
                    )
                )
    f = pd.DataFrame(rows)
    f.to_csv(R / "v3_prefix.csv", index=False)
    assert f.same.all()


def auc_many(y, p, w):
    # Paired bootstrap weights for positive vs negative score pairs, ties split.
    b = rankdata(p, method="dense").astype(int) - 1
    bins = np.eye(b.max() + 1)[b]
    pos = (w * y) @ bins
    neg = (w * (1 - y)) @ bins
    den = pos.sum(axis=1) * neg.sum(axis=1)
    return (pos * (neg.cumsum(axis=1) - 0.5 * neg)).sum(axis=1) / np.where(
        den, den, np.nan
    )


def paired():
    rng = np.random.default_rng(4131)
    rows = []

    def put(asset, metric, v):
        v = np.asarray(v)
        lt, gt = np.nanpercentile(v[1:], [2.5, 97.5])
        rows.append(
            dict(
                asset=asset,
                metric=metric,
                value=v[0],
                lo=lt,
                hi=gt,
                valid=np.isfinite(v[1:]).sum(),
            )
        )

    df = pd.read_csv(R / "pa_events.csv").dropna(subset=["recovery"])
    for a, g in df.groupby("asset"):
        tr = g[(g.period == "history") & (g.hour + 24 < 17544)]
        te = g[g.period == "evaluation"]
        idx = (te.hour.values - 17544) // 168
        n = 50
        assert idx.min() >= 0 and idx.max() < n
        w = np.vstack([np.ones(n), rng.multinomial(n, [1 / n] * n, size=2000)])[:, idx]
        y = (tr.recovery > 0).astype(float)
        z = (te.recovery > 0).values.astype(float)
        auc = {}
        for col in ["math", "cycle"]:
            m = y.groupby(tr[col]).agg(["sum", "size"])
            p = (
                te[col]
                .map((m["sum"] + 10 * y.mean()) / (m["size"] + 10))
                .fillna(y.mean())
            )
            auc[col] = auc_many(z, p, w)
            assert np.isclose(auc[col][0], roc_auc_score(z, p))
        put(a, "cycle_minus_math_auc", auc["cycle"] - auc["math"])

        def mean(mask):
            ww = w * mask
            return (
                ww
                @ te.recovery.values
                / np.where(ww.sum(axis=1) > 0, ww.sum(axis=1), np.nan)
            )

        put(
            a,
            "filled_minus_unfilled_return",
            mean(te.filled.values) - mean(~te.filled.values),
        )
    pd.DataFrame(rows).to_csv(R / "pa_paired.csv", index=False)


if __name__ == "__main__":
    causal()
    paired()
