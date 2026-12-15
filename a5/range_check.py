"""Price feasibility bounds for independent Dummy episodes. No order repricing."""

from common import *


def run():
    rows = []
    for a in coins:
        d = bars(a, 15)
        for variant in ["episodes", "guard"]:
            tape = pd.read_csv(R / f"{variant}_{a}.csv.gz").dropna(subset=["fill"])
            for name, g in tape.groupby("route"):
                for label, z in g.groupby(
                    np.where(g.start >= 70176, "2026", "2024-25")
                ):
                    fill = d.iloc[z["fill"].astype(int)].reset_index(drop=True)
                    side = z.side.values
                    entry = fill.close.values / (1 + side * z.first_ret.values)
                    diff = np.maximum(fill.low.values - entry, entry - fill.high.values)
                    outside = diff > 1e-8 * entry
                    gross = z.gross.values
                    assert np.allclose(gross, z.grossR * z.relrisk, atol=1e-12)
                    assert (
                        np.where(
                            side > 0, fill.low.values - entry, entry - fill.high.values
                        )[outside]
                        > 0
                    ).all()
                    for bp in [0, 5, 12, 20]:
                        pnl = gross - (2 + side * gross) * bp / 10000

                        def total(mask):
                            return np.prod(1 + pnl[mask]) - 1

                        rows.append(
                            dict(
                                asset=a,
                                route=name,
                                period=label,
                                bp=bp,
                                trades=len(z),
                                outside=outside.sum(),
                                fraction=outside.mean(),
                                outside_already_crossed=z.stale.values[outside].sum(),
                                gross_all_bp=1e4 * gross.mean(),
                                gross_inside_bp=1e4 * gross[~outside].mean(),
                                net_all=total(slice(None)),
                                net_inside_only=total(~outside),
                                net_outside_only=total(outside),
                            )
                        )
    f = pd.DataFrame(rows)
    ref = pd.read_csv(R / "engine.csv").query("cap == 1")
    joint = f.merge(ref, on=["asset", "route", "period", "bp"], validate="one_to_one")
    assert len(joint) == 72 and np.allclose(joint.net_all, joint.net)
    f.to_csv(R / "price_range.csv", index=False)
    print(
        f.query("bp==0")[
            [
                "asset",
                "route",
                "period",
                "trades",
                "outside",
                "fraction",
                "gross_inside_bp",
                "net_inside_only",
            ]
        ].to_string(index=False)
    )


if __name__ == "__main__":
    run()
