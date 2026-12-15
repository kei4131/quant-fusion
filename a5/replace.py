"""Swap one factor or one exposure scale on the AlphaMaster valuation path."""

from valuation import *

sys.path.insert(0, str(W / "quant-math/src"))
from zones import measure


def run():
    seed()
    data = raw()
    lag = []
    for i, a in enumerate(coins):
        d = pd.DataFrame({k: data[k][i].numpy().astype(float) for k in data})
        d["time"] = pd.to_datetime(d.time, unit="s")
        f = measure(
            d.rename(
                columns=dict(
                    open="o", high="h", low="l", close="c", volume="v", time="t"
                )
            )
        )
        lag.append((f.pos - f.m24).fillna(0).values)
    alt = positions(
        StackVM._normalize_output(torch.tensor(np.array(lag), dtype=torch.float32))
    ).numpy()
    original = np.load(R / "original_position.npz")["position"]
    ret = MT5DataManager._compute_target_ret(data["open"]).numpy()
    rows = []
    for name, p in [("lagfactor", alt[:, 6599:]), ("half", original / 2)]:
        for period, start, stop in [("2024-25", 0, 17544), ("2026", 17544, 25899)]:
            for i, a in enumerate(coins):
                x = p[i, start : stop - 1].astype(float)
                ref = original[i, start : stop - 1].astype(float)
                lo = 6600 + start
                hi = 6600 + stop
                for row in evaluate(
                    name,
                    a,
                    period,
                    x,
                    data["open"][i, lo:hi].numpy().astype(float),
                    ret[i, lo - 1 : hi - 2],
                ):
                    row.update(
                        direction_changed=np.mean(np.sign(x) != np.sign(ref)),
                        exposure_changed=np.mean(x != ref),
                    )
                    rows.append(row)
    pd.DataFrame(rows).to_csv(R / "alpha_replace.csv", index=False)


if __name__ == "__main__":
    run()
