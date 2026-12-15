"""Read-only integrity checks. --cache adds path and order reconstruction."""

from common import *
import subprocess


def check():
    freeze = json.loads((R / "freeze.json").read_bytes())
    for p, h in freeze["artifacts"].items():
        assert sha(p) == h, p
    assert len(freeze["ids"]) == 4
    for k in ["a3", "a4"]:
        subprocess.run(["sha256sum", "--quiet", "-c", k + "/SHA256SUMS"], check=True)
    accounts = pd.read_csv(R / "engine.csv")
    assert len(accounts) == 96
    tests = 0
    for a in coins:
        g = pd.concat(
            [pd.read_csv(R / f"{x}_{a}.csv.gz") for x in ["episodes", "guard"]]
        )
        for key, tape in g.groupby("route"):
            assert len(tape) == 1077
            assert (tape.end.values[:-1] < tape.start.values[1:]).all()
            filled = tape.dropna(subset=["fill"])
            assert (
                (filled["fill"] > filled.start) & (filled["fill"] <= filled.end)
            ).all()
            for window in accounts[
                (accounts.asset == a) & (accounts.route == key)
            ].itertuples():
                f = filled[(filled.start >= 70176) == (window.period == "2026")]
                gross = f.grossR * f.relrisk
                net = gross - (2 + gross * f.side) * window.bp / 1e4
                assert np.isclose(
                    (1 + window.cap * net).prod(), 1 + window.net, atol=1e-9, rtol=0
                )
                assert len(f) == window.trades
                tests += 1
    audit = pd.read_csv(R / "price_range.csv")
    assert len(audit) == 72
    assert np.allclose(
        (1 + audit.net_inside_only) * (1 + audit.net_outside_only), 1 + audit.net_all
    )
    assert audit.query("bp==0 and route=='DummyDecider'").outside.sum() == 1123
    assert audit.query("bp==0 and route=='ValidStop'").outside.sum() == 1
    public = pd.read_csv(R / "pa_public.csv")
    assert len(public) == 7 and public.same.all() and public.stage1_strict_agree.all()
    assert public.stage2_strict_agree.sum() == 6
    assert public.gated.sum() == 1 and public.order_type.eq("不下单").all()
    cuts = pd.read_csv(R / "v3_prefix.csv")
    assert len(cuts) == 144 and cuts.same.all()
    paired = pd.read_csv(R / "pa_paired.csv")
    assert len(paired) == 6 and paired.valid.eq(2000).all()
    from sklearn.metrics import roc_auc_score

    flow = pd.read_csv(R / "flow_cards.csv", float_precision="round_trip")
    assert not flow.duplicated(["asset", "bar"]).any()
    assert (flow.changed == (flow.common < flow.n)).all()
    for row in pd.read_csv(R / "flow_metrics.csv").itertuples():
        part = flow[(flow.asset == row.asset) & (flow.period == row.period)]
        assert len(part) == row.n
        assert np.isclose(
            roc_auc_score(part.credit > 0, part[row.method]),
            row.auc,
            atol=1e-12,
        )
        assert np.isclose(abs(part.credit - part[row.method]).mean(), row.mae_R)
    sr = pd.read_csv(R / "sr_levels.csv")
    assert (abs(sr.rows * sr.touch - sr.resolved - sr.unresolved) < 1e-8).all()
    alpha = pd.read_csv(R / "alpha.csv")
    assert len(alpha) == 275
    for name, group in alpha.groupby("model"):
        info = json.loads((R / (name + ".json")).read_text())
        assert len(info["evaluations"]) == 2304 and info["steps"] == 12
        with np.load(R / (name + ".npz"), allow_pickle=False) as w:
            assert all(np.isfinite(w[k]).all() for k in w.files)
        p = np.load(R / (name + "_position.npz"), allow_pickle=False)["position"]
        assert np.max(abs(p)) <= 1
        for (asset, period), g in group.groupby(["asset", "period"]):
            assert g.sort_values("bp").net.is_monotonic_decreasing
            i = coins.index(asset) if asset in coins else 0
            lo = 17544 if period == "2026" else 0
            hi = 17544 if period == "2024-25" and asset in coins else p.shape[1] - 1
            x = p[i, lo : hi - 1].astype(float)
            turn = abs(np.diff(np.r_[0.0, x]))
            assert np.allclose(turn.sum() + abs(x[-1]), g.turnover)
            assert np.ptp(g.author_sum_log + g.bp * turn.sum() / 10000) < 1e-9
            if "--cache" in sys.argv:
                prices = (
                    bars(asset if asset in coins else "GOLD")
                    .open.to_numpy()
                    .astype("float32")
                    .astype(float)
                )
                prices = (
                    prices
                    if asset in coins
                    else prices[bars("GOLD").time >= 1704067200]
                )
                v = x * np.diff(prices[lo:hi]) / prices[lo : hi - 1]
                turn[-1] += abs(x[-1])
                for row in g.itertuples():
                    nav = np.cumprod(1 + v - turn * row.bp * 1.0e-4)
                    assert abs(nav[-1] - 1 - row.net) < 1.0e-8
    print(
        "Verified A3/A4,",
        tests,
        "accounts, PA routes, SR labels,",
        len(alpha),
        "Alpha valuations",
    )
    native = pd.read_csv(R / "native.csv")
    assert len(native) == 365
    for key, g in native.groupby(["method", "mode", "asset", "period"]):
        assert g.trades.nunique() == 1 and g.reported_dd.eq(0).all()
        assert g.sort_values("bp").closed_net.is_monotonic_decreasing
        assert np.ptp(g.total_return + g.bp * g.turnover / 10000) < 1e-4
    extra = pd.read_csv(R / "seeds.csv")
    assert len(extra) == 60
    for seed in extra.model.unique():
        with np.load(R / (seed + ".npz"), allow_pickle=False) as w:
            assert all(np.isfinite(w[k]).all() for k in w.files)
    ex = pd.read_csv(R / "exit_tape.csv.gz").pivot(
        index=["asset", "start"], columns="route", values="fill"
    )
    assert ex.original.equals(ex.breakeven)
    lc = pd.read_csv(R / "lifecycle.csv").pivot(
        index=["asset", "start"], columns="route", values="fill"
    )
    assert lc.Extend.equals(lc.Limit)
    print("Verified native fees, exit and dynamic paths, extra seeds")


def cache():
    from trader import episode, DummyDecider

    for a in coins:
        d = trader(a)
        assert len(d) == 103596 and int(d.time.iat[-1]) + 900 == end.value // 10**9
        rows = pd.read_csv(R / f"episodes_{a}.csv.gz")
        for i in [0, 1, 100, 735, 1076]:
            r = rows.iloc[i]
            z, ep = episode(d, int(r.start), a, DummyDecider)
            assert z["outcome"] == r.outcome and r.end == z["end"]
            if ep.gross_R is not None:
                assert np.isclose(ep.gross_R, r.grossR)
        for m in [15, 60, 240, 1440]:
            g = bars(a, m)
            expected = json.loads((R / "data.json").read_text())[a + str(m)]
            assert [
                len(g),
                hashlib.sha256(g.values.astype("<f8").tobytes()).hexdigest(),
            ] == expected
    print("Verified 12 series and 15 original-engine episodes")


if __name__ == "__main__":
    check()
    if "--cache" in sys.argv:
        cache()
