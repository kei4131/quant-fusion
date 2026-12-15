"""Retain baseline then test the alternative mentioned in engine.py:233."""

from trader import *
from engine_metrics import summarize
from sim import data as D

original = engine._do_half_tp1


def breakeven(pos):
    original(pos)
    pos.sl = pos.entry


def run():
    metrics = []
    details = []
    for a in ["GOLD", "TICK", *coins]:
        d = trader(a)
        config.TICK_DIR = K if a == "TICK" else K / "absent"
        D._load_tick_month.cache_clear()
        start = {"GOLD": int(np.searchsorted(d.time, 1704067200)), "TICK": 288}.get(
            a, 288
        )
        starts = range(start, len(d), 96)
        for route in ["original", "breakeven"]:
            if route == "original" and a in coins:
                g = (
                    pd.read_csv(R / f"episodes_{a}.csv.gz")
                    .query("route=='DummyDecider'")
                    .copy()
                )
            else:
                try:
                    if route == "breakeven":
                        engine._do_half_tp1 = breakeven
                    g = pd.DataFrame(
                        [episode(d, i, a, DummyDecider)[0] for i in starts]
                    )
                finally:
                    engine._do_half_tp1 = original
            g["route"] = route
            details.append(g)
            for lo, hi in (
                [(0, 70176), (70176, len(d))] if a in coins else [(start, len(d))]
            ):
                for bp in [0, 5, 12, 20]:
                    x = summarize(a, route, g, d.close.values, lo, hi, bp, 1)
                    if a not in coins:
                        x["period"] = "2025-06" if a == "TICK" else "2024-25partial"
                    metrics.append(x)
    df = pd.concat(details)
    pair = df.pivot(index=["asset", "start"], columns="route", values="fill")
    assert pair.original.equals(pair.breakeven)
    df.to_csv(
        R / "exit_tape.csv.gz", index=False, compression=dict(method="gzip", mtime=0)
    )
    pd.DataFrame(metrics).to_csv(R / "exit_test.csv", index=False)


if __name__ == "__main__":
    run()
