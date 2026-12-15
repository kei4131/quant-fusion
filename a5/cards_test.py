"""Probe real action paths without supplying any synthetic model responses."""

from trader import *
from microstructure.profile import from_frame
from sim.card_features import features, similarity
from sim import prompt


def context(df, i, a):
    return dict(
        symbol=a + "USDT",
        source="binance_spot",
        interval="15m",
        profile=from_frame(df.iloc[max(0, i - 576) : i + 1]),
    )


def probe(a):
    df = trader(a)
    results = []
    with tempfile.TemporaryDirectory() as td:
        storage(Path(td))
        for i in range(288, 96 * 200, 96):
            row, ep = episode(df, i, a, DummyDecider)
            for c in cards.extract_cards_from_episode(dataclasses.asdict(ep), df):
                j = c["meta"]["bar_index"]
                t = c["meta"]["decision_time"]
                ctx = context(df, j, a)
                c["market_context"] = ctx
                q = features(ctx)
                assert q
                picked = cards.pick_cards(c["cycle"], t, ctx)
                unranked = cards.pick_cards(c["cycle"], t)
                assert all(p["meta"]["end_time"] < t for p in picked)
                if len(picked) >= 10:

                    def sim(p):
                        return similarity(q, features(p["market_context"]))

                    def mean(group):
                        return np.mean([sim(p) for p in group[:10]])

                    results.append(
                        dict(
                            asset=a,
                            bar=j,
                            credit=c["credit_R"],
                            retrieved=len(picked),
                            changed=[p["card_id"] for p in picked[:10]]
                            != [p["card_id"] for p in unranked[:10]],
                            ranked=mean(picked),
                            default=mean(unranked),
                            event=ctx["profile"].get("event"),
                        )
                    )
                cards.save_cards([c])
        p = cards.pick_cards_text("震荡区间", int(df.time.iat[96 * 201]))
        s, u = prompt.build_decide_prompt(
            df.iloc[96 * 201 - 100 : 96 * 201],
            prompt.state_to_text(engine.EpisodeState()),
            "震荡区间",
            p,
        )
        print(a, len(results), len(p), len(s) + len(u))
    return results


if __name__ == "__main__":
    df = pd.DataFrame(sum((probe(a) for a in coins), []))
    df.to_csv(R / "card_rank.csv", index=False)
