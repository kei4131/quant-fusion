"""C mechanical branch coverage on historical bars. No model responses."""

from trader import *
from engine_metrics import summarize


class Limit(DummyDecider):
    stage = 0
    extend = False

    def decide(self, ctx, state):
        a = ctx.atr.iat[-1]
        c = ctx.close.iat[-1]
        if state.position:
            if self.extend and self.stage < 4:
                self.stage = 4
                return engine.BarDecision("modify", tp2=state.position.tp2 + a)
        elif self.stage == 1:
            self.stage = 2
            return engine.BarDecision("cancel")
        elif self.stage in [0, 2]:
            price = c - (1 if self.stage == 0 else 0.25) * a
            self.stage += 1
            return engine.BarDecision(
                "place_limit",
                side="buy",
                entry=price,
                sl=price - 2 * a,
                tp1=price + 3 * a,
                tp2=price + 5 * a,
            )
        return engine.BarDecision("hold")


class Extend(Limit):
    extend = True


def run():
    out = []
    metrics = []
    for a in coins:
        d = trader(a)
        for cls in [Limit, Extend]:
            rows = []
            for i in range(288, len(d), 96 * 7):
                r, ep = episode(d, i, a, cls)
                r.pop("stale", None)
                r["stale"] = np.nan
                r["entry_gap"] = np.nan
                for action in ["place_limit", "cancel", "modify"]:
                    act = [
                        s["extra"]
                        for s in ep.steps
                        if s.get("decision", {}).get("action") == action
                        and s["extra"]["applied"]
                    ]
                    r[action] = len(act)
                    r[action + "_review"] = sum("counterfactual" in e for e in act)
                rows.append(r)
            out.extend(rows)
            frame = pd.DataFrame(rows)
            for lo, hi in [(0, 70176), (70176, len(d))]:
                for bp in [0, 5, 12, 20]:
                    m = summarize(a, cls.__name__, frame, d.close.values, lo, hi, bp, 1)
                    for k in ["stale", "open_past", "avg_gap_bp"]:
                        m.pop(k)
                    metrics.append(m)
    df = pd.DataFrame(out)
    for field in ["fill", "placed", "cancel", "place_limit"]:
        assert (
            df[df.route == "Limit"][field]
            .reset_index(drop=True)
            .equals(df[df.route == "Extend"][field].reset_index(drop=True))
        )
    df.to_csv(R / "lifecycle.csv", index=False)
    pd.DataFrame(metrics).to_csv(R / "lifecycle_metrics.csv", index=False)


if __name__ == "__main__":
    run()
