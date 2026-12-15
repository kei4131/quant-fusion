"""Read the accepted A4 order tapes, do not regenerate signals or fit models."""

from common import *
import heapq


def check():
    ref = pd.read_csv(R / "frozen_reference.csv").set_index("model")
    result = []
    split = 17544 * 60
    total = 1553940
    prices = {
        a: np.concatenate(
            [
                np.load(Path("cache") / f"{a}.npy"),
                np.load(Path("cache/a3") / f"{a}.npy"),
            ]
        )[:, 3]
        for a in coins
    }
    for source in ["second", "refit"]:
        orders = pd.read_csv(f"a4/results/{source}_orders.csv.gz")
        daily = pd.read_csv(f"a4/results/{source}_daily.csv")
        for name in ref.index.intersection(daily.columns):
            tape = orders[orders.model == name]
            for bp in [0, 5, 12, 20]:
                fee = bp * 1e-4
                pnl = np.zeros(total)
                exposure = np.zeros(total)
                book = np.zeros(total)
                reserve = np.zeros(total)
                q = []
                cash = 1.0
                for r in tape.itertuples():
                    while q and q[0][0] <= r.s:
                        cash += heapq.heappop(q)[1]
                    budget = min(cash, r.cap * (cash + sum(x[2] for x in q)))
                    if bp == 12:
                        assert abs(budget - r.budget) < 1e-10
                    cash -= budget
                    reserve[r.s : r.j if r.j >= 0 else r.end] += budget
                    gain = 0
                    if r.j >= 0:
                        gain = budget * (r.sell * (1 - fee) / (r.p * (1 + fee)) - 1)
                        pnl[r.end - 1] += gain
                        exposure[r.j : r.end - 1] += (
                            budget * prices[r.a][r.j : r.end - 1] / (r.p * (1 + fee))
                        )
                        book[r.j : r.end - 1] += budget
                    heapq.heappush(q, (r.end, gain + budget, budget))
                nav = 1 + pnl.cumsum() + exposure - book
                assert abs(nav[-1] - 1 - ref.loc[name, "r" + str(bp)]) < 1e-10
                if bp == 12:
                    assert (
                        np.max(
                            abs(
                                nav[np.unique(np.r_[1439:total:1440, total - 1])]
                                - daily[name]
                            )
                        )
                        < 1e-10
                    )
                for period, a, b in [("2024-25", 0, split), ("2026", split, total)]:
                    z = np.r_[nav[a - 1] if a else 1, nav[a:b]]
                    filled = tape[(tape.j >= a) & (tape.j < b)]
                    pos = pnl[a:b][pnl[a:b] > 0]
                    result.append(
                        dict(
                            name=name,
                            bp=bp,
                            period=period,
                            n=len(filled),
                            hours=(filled.end - filled.j).mean() / 60,
                            net=z[-1] / z[0] - 1,
                            dd=(z / np.maximum.accumulate(z) - 1).min(),
                            usage=(exposure[a:b] / nav[a:b]).mean(),
                            pending=(reserve[a:b] / nav[a:b]).mean(),
                            top3_minutes=sum(sorted(pos)[-3:]) / sum(pos),
                        )
                    )
    assert len(result) == 32
    pd.DataFrame(result).to_csv(R / "parallel.csv", index=False)


if __name__ == "__main__":
    check()
