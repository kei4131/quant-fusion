from alpha import *
from model_core.vm import StackVM
from model_core.backtest import MT5Backtest, estimate_periods_per_year

names = ["original", "random", "A1", "T32", "T64", "T128", "pg", "evolve", "plain"]


def evaluate(name, asset, period, p, o, logret):
    # Each signal t holds from open t+1 to open t+2, flat at either end.
    prev = np.r_[0, p[:-1]]
    turn = abs(p - prev)
    switched = np.sign(prev) != np.sign(p)
    groups = np.cumsum(switched)
    n = np.count_nonzero(switched & (p != 0))
    simple = o[1:] / o[:-1] - 1
    assert np.max(abs(np.log1p(simple) - logret)) < 1.0e-5
    for bp in (0, 3, 5, 12, 20):
        # Cost of closing at the final open; training score omits this extra trade.
        raw = p * logret - turn * bp / 1e4
        net = p * simple - turn * bp / 1e4
        net[-1] -= abs(p[-1]) * bp / 1e4
        nav = np.r_[1, np.cumprod(1 + net)]
        assert nav.min() > 0
        profit = np.bincount(groups, weights=np.diff(nav))
        pos = profit[profit > 0]
        yield dict(
            model=name,
            asset=asset,
            period=period,
            bp=bp,
            n=n,
            changes=(turn > 0).sum() + int(p[-1] != 0),
            exposure=abs(p).mean(),
            long=(p > 0).mean(),
            short=(p < 0).mean(),
            hours_active=(p != 0).sum() / max(1, n),
            turnover=turn.sum() + abs(p[-1]),
            author_sum_log=raw.sum(),
            net=nav[-1] - 1,
            dd=(nav / np.maximum.accumulate(nav) - 1).min(),
            top3=sum(sorted(pos)[-3:]) / sum(pos) if len(pos) else None,
        )


def main(subset, extra=False):
    seed()
    rows = []
    checks = []
    vm = StackVM()
    for assets, src, methods in [
        (coins, raw, names + ["seed_4132", "seed_4133"]),
        (["XAU"], gold, ["gold"]),
    ]:
        chosen = [m for m in methods if m in subset]
        if not chosen:
            continue
        bundle = src()
        t = bundle["time"][0].numpy()
        data = dm(bundle)
        split = np.searchsorted(t, 1704067200)
        cuts = [split, split + (len(t) - split) // 2, len(t) - 500]
        prefixes = [
            dm({k: v[:, :c].contiguous() for k, v in bundle.items()}).feat_tensor
            for c in cuts
        ]
        print(assets, split, t[-1])
        for name in chosen:
            model = json.loads((R / (name + ".json")).read_text())
            f = vm.execute(model["tokens"], data.feat_tensor)
            p = positions(f).numpy().astype(float)
            assert np.isfinite(p).all()
            delta = [
                abs(
                    p[:, :c] - positions(vm.execute(model["tokens"], feat)).numpy()
                ).max()
                for c, feat in zip(cuts, prefixes)
            ]
            print(name, delta)
            np.savez_compressed(
                R / (name + "_position.npz"),
                position=p[:, split - 1 :].astype("float32"),
            )
            for period, lo, hi in [
                ("2024-25", split, np.searchsorted(t, 1767225600)),
                ("2026", np.searchsorted(t, 1767225600), len(t)),
            ]:
                if hi <= lo + 2:
                    continue
                ix = slice(lo - 1, hi - 2)
                score = MT5Backtest()
                score.periods_per_year = estimate_periods_per_year(bundle["time"])
                value, tail = score.evaluate(f[:, ix], {}, data.target_ret[:, ix])
                checks.append(
                    dict(
                        model=name,
                        period=period,
                        formula=model["formula"],
                        val=model["score"],
                        params=model["parameters"],
                        prefix_max=max(delta),
                        original_score=value.item(),
                        last20_mean=tail,
                    )
                )
                for i, a in enumerate(assets):
                    rows.extend(
                        evaluate(
                            name,
                            a,
                            period,
                            p[i, ix],
                            bundle["open"][i, lo:hi].numpy().astype(float),
                            data.target_ret[i, ix].numpy(),
                        )
                    )
    pd.DataFrame(rows).to_csv(R / ("seeds.csv" if extra else "alpha.csv"), index=False)
    pd.DataFrame(checks).to_csv(
        R / ("seed_checks.csv" if extra else "alpha_checks.csv"), index=False
    )


if __name__ == "__main__":
    main(sys.argv[1:] or names + ["gold"], extra="seed_4132" in sys.argv)
