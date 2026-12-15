from trader import *


class ValidStop(DummyDecider):
    def decide(self, ctx, state):
        dec = super().decide(ctx, state)
        if (
            dec.action == "place_stop"
            and (1 if dec.side == "buy" else -1) * (ctx.close.iat[-1] - dec.entry) >= 0
        ):
            return engine.BarDecision("hold", reason="A5 veto")
        return dec


for a in coins:
    d = trader(a)
    rows = [episode(d, i, a, ValidStop)[0] for i in range(288, len(d), 96)]
    assert not any(x.get("stale") for x in rows)
    pd.DataFrame(rows).to_csv(
        R / f"guard_{a}.csv.gz", index=False, compression=dict(method="gzip", mtime=0)
    )
