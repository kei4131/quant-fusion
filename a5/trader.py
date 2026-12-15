"""Author's engine & dummy, with separate calendar and notional reporting."""

from common import *
import random, tempfile, dataclasses
from collections import Counter

sys.path.insert(0, str(W / "Self-Evolving_Trader"))
from sim import cards, labels, engine, config, llm
from sim.dummy_decider import DummyDecider


def offline(*a, **k):
    raise RuntimeError("offline")


llm.chat = offline


class Rolling(DummyDecider):
    def plan(self, warmup):
        z = super().plan(warmup)
        # Change only the two centres. Keep cycle and 0.75 ATR bands.
        z.upper = warmup.high.tail(168).max()
        z.lower = warmup.low.tail(168).min()
        return z


def episode(df, i, a, cls):
    rng = random.Random(42)
    r = engine.EpisodeRunner(cls(rng), f"{a}_{i}", use_ticks=a == "TICK")
    r.begin(df, i - 1)
    for j in range(i, min(i + 80, len(df))):
        if r.feed(df, j):
            break
    r.finish_data_end()
    ep = r.ep
    row = dict(
        asset=a,
        route=cls.__name__,
        start=i,
        end=j,
        cycle=ep.cycle,
        outcome=ep.outcome,
        grossR=ep.gross_R,
        rezones=r.rezone_count,
    )
    steps = ep.steps
    row["calls"] = sum(
        "decision" in s and s["decision"]["action"] not in ("filled", "auto_exit")
        for s in steps
    )
    row["placed"] = any(s.get("pending") for s in steps)
    if ep.gross_R is not None:
        fi = next(
            s["bar_index"]
            for s in steps
            if s.get("decision", {}).get("action") == "filled"
        )
        pos = r.state.position
        half = next(
            (
                s["bar_index"]
                for s in steps
                if (s.get("position") or {}).get("half_closed")
            ),
            None,
        )
        entry = pos.entry
        side = 1 if pos.side == "buy" else -1
        risk = r.state.risk
        gross = ep.gross_R * risk / entry
        fee = engine.ExecutionCosts(commission=1).cost_R(
            pos,
            entry
            + side
            * (ep.gross_R - pos.realized_R)
            * risk
            * (2 if pos.half_closed else 1),
            risk,
        )
        assert abs(fee * risk / entry - (2 + side * gross) * 1e-4) < 1e-10
        order = next(s for s in steps if s.get("pending"))
        row.update(
            fill=fi,
            half=half,
            side=side,
            relrisk=risk / entry,
            gross=gross,
            feeR=fee,
            stale=int(side * (order["bar"][3] - entry) >= 0),
            entry_gap=side * (df.open.iat[fi] / entry - 1),
            half_ret=pos.realized_R * risk / entry,
            first_ret=side * (df.close.iat[fi] / entry - 1),
        )
    return row, ep


def run(a):
    d = trader(a)
    rng = random.Random(42)
    sim = [
        engine.run_episode(d, DummyDecider(rng), f"ep_{k:04d}", rng) for k in range(200)
    ]
    rs = [e.result_R for e in sim if e.result_R is not None]
    summary = dict(
        random200=dict(
            counts=dict(Counter(e.outcome for e in sim)), n=len(rs), avgR=np.mean(rs)
        )
    )
    rows = []
    with tempfile.TemporaryDirectory() as td:
        storage(Path(td))
        cnt = Counter()
        for cls in [DummyDecider, Rolling]:
            for i in range(288, len(d), 96):
                x, ep = episode(d, i, a, cls)
                rows.append(x)
                if cls is DummyDecider and i < 96 * 200:
                    e = dataclasses.asdict(ep)
                    lab = labels.compute_labels(e, d)
                    if lab:
                        cnt[lab["tb_label"]] += 1
                    cs = cards.extract_cards_from_episode(e, d)
                    cnt["cards"] += len(cs)
                    cnt["credit"] += sum(c["credit_R"] is not None for c in cs)
                    cnt["timing"] += sum(
                        "timing_delta_R" in (c["counterfactual"] or {}) for c in cs
                    )
                    cards.save_cards(cs)
                    if i + 96 < len(d):
                        t = int(d.time.iat[i + 96])
                        picked = cards.pick_cards("震荡区间", t)
                        assert all(c["meta"]["end_time"] < t for c in picked)
                        cnt["retrievals"] += bool(picked)
                        cnt["returned"] += len(picked)
            print(a, cls, len(rows))
        cnt["fallback_compressions"] = (
            len(config.COMPRESS_LOG.read_text().splitlines())
            if config.COMPRESS_LOG.exists()
            else 0
        )
        cnt["active"] = len(cards.load_cards("震荡区间"))
        summary["first197"] = dict(cnt)
    write("engine_" + a + ".json", summary)
    pd.DataFrame(rows).to_csv(
        R / f"episodes_{a}.csv.gz",
        index=False,
        compression=dict(method="gzip", mtime=0),
    )


if __name__ == "__main__":
    run(sys.argv[1])
