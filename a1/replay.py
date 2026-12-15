import numpy as np
import pandas as pd
from pathlib import Path
from scipy.optimize import brentq

out = Path("a1/results")
T = 1052640


def stamp(i):
    return pd.Timestamp("2024-01-01") + pd.Timedelta(minutes=int(i))


def metrics(g, w, used, orders, marks):
    g = np.array(g)
    w = np.array(w)

    def logret(b):
        return np.log1p(w * ((1 + g) * (10000 - b) / (10000 + b) - 1))

    r = logret(12)
    eq = np.r_[1, np.concatenate(marks)] if len(marks) else np.ones(1)
    ans = dict(
        orders=orders,
        n=len(r),
        exposure=used / T,
        dd=(eq / np.maximum.accumulate(eq) - 1).min(),
        **{f"r{b}": np.expm1(logret(b).sum()) for b in (0, 5, 12, 20)},
    )
    if len(r):
        ans.update(
            be=brentq(lambda b: logret(b).sum(), -9900, 9900),
            win=(r > 0).mean(),
            worst=np.expm1(r.min()),
            drop3=np.expm1(np.sort(r)[:-3].sum()),
            mean_bp=np.expm1(r).mean() * 1e4,
        )
    return ans


class Market:
    def __init__(self, a):
        self.a = a
        self.full = pd.read_pickle("cache/" + a + ".pkl")
        self.f = self.full.query("t>='2024'").reset_index(drop=True)
        self.o, self.h, self.l, self.c = np.load("cache/" + a + ".npy").T
        self.arr = {k: self.f[k].to_numpy() for k in self.f}
        self.rows = []
        self.books = {}

    def run(
        self,
        name,
        mask,
        mode="pull",
        bp=0,
        delay=0,
        hold=24,
        exit="time",
        depth=0.5,
        wait=180,
        size=None,
        save=False,
        intents=False,
        refresh=30,
    ):
        x = self.arr
        last = 0
        orders = []
        gross = []
        weights = []
        used = 0
        nav = 1.0
        marks = []
        for i in np.flatnonzero(mask & x["usable"]):
            start = (i + 1) * 60
            if (not intents and start < last) or start + wait + (hold - 1) * 60 > T:
                continue
            a = x["atr"][i]
            ref = x["c"][i]
            stop = start + wait
            cash = 1 if size is None else size[i]
            fills = []

            def limit(b, e, p, w):
                ok = self.l[b:e] < p * (1 - bp / 10000)
                if ok.any():
                    fills.append((b + int(ok.argmax()), p, w))

            b = start + delay
            if mode in ["confirm", "confirmPull"]:
                b += 60
                if self.c[start + 59] <= ref:
                    last = start + 60
                    orders.append((start, last, [], None, None))
                    continue
            if mode in ["market", "confirm"]:
                fills = [(b, self.o[b], cash)]
            elif mode == "split":
                for multiple in [0.25, 0.75]:
                    limit(b, stop, ref - multiple * a, cash / 2)
            elif mode == "dynamic":
                for j in range(b, stop, refresh):
                    limit(
                        j,
                        min(stop, j + refresh),
                        min(ref, self.c[j - 1]) - 0.35 * a,
                        cash,
                    )
                    if fills:
                        break
            else:
                limit(b, stop, ref - depth * a, cash)
                if not fills and mode == "fallback":
                    fills = [(stop, self.o[stop], cash)]
            if not fills:
                last = stop
                orders.append((start, last, [], None, None))
                continue
            j = fills[0][0]
            end = (j // 60 + hold) * 60
            if end > T:
                raise ValueError("incomplete")
            if exit == "vol":
                end = (j // 60 + (12 if x["risk"][i] > 0.15 else 24)) * 60
            price = fills[0][1]
            if exit in ["trend", "trail", "protect", "reverse", "target", "scale"]:
                peak = price
                for k in range(j // 60, end // 60 - 1):
                    now = x["c"][k]
                    peak = max(peak, now)
                    if (
                        (exit == "trend" and x["trend"][k] < 0)
                        or (exit == "trail" and now < peak - 2 * a)
                        or (
                            exit == "protect"
                            and peak > price + 2 * a
                            and now < price + 0.5 * a
                        )
                        or (exit == "reverse" and x["m6"][k] < -2)
                        or (exit == "target" and x["res"][k])
                    ):
                        end = (k + 1) * 60
                        break
            sell = self.c[end - 1]
            if (
                exit in ["trend", "trail", "protect", "reverse", "target"]
                and end < (j // 60 + hold) * 60
            ):
                sell = self.o[end]
            if exit == "scale":
                sell = (sell + self.c[end - 721]) / 2
            w = sum(v for _, _, v in fills)
            cost = w / sum(v / p for _, p, v in fills)
            gross.append(sell / cost - 1)
            weights.append(w)
            used += sum((end - t) * v for t, p, v in fills)
            # hourly marks, plus actual exit. Include staged entries and partial liquidation.
            clocks = np.arange((j // 60 + 1) * 60 - 1, end, 60)
            m = np.ones(len(clocks))
            for t, p, v in fills:
                m += np.where(clocks >= t, v * (self.c[clocks] / p / 1.0012 - 1), 0)
                if exit == "scale":
                    m += np.where(
                        clocks >= end - 721,
                        0.5
                        * v
                        * (self.c[end - 721] * 0.9988 - self.c[clocks])
                        / p
                        / 1.0012,
                        0,
                    )
            m[-1] = 1 + w * (sell / cost * 0.9988 / 1.0012 - 1)
            marks.append(nav * m)
            nav *= m[-1]
            last = end
            orders.append((start, end, fills, sell, nav))
        row = dict(
            asset=self.a,
            name=name,
            mode=mode,
            bp=bp,
            delay=delay,
            hold=hold,
            exit=exit,
            refresh=refresh,
            depth=(0.35 if mode == "dynamic" else depth),
            wait=wait,
            signals=int(np.sum(mask & x["usable"])),
            **metrics(gross, weights, used, len(orders), marks),
        )
        self.rows.append(row)
        if save or not intents:
            self.books[name] = orders
        return row

    def dump(self):
        pd.DataFrame(self.rows).to_csv(out / (self.a + ".csv"), index=False)
        data = []
        for name, orders in self.books.items():
            for s, e, fills, p, nav in orders:
                for j, price, w in fills or [(None, None, 0)]:
                    data.append([name, s, e, j, price, w, p, nav])
        pd.DataFrame(
            data, columns="name start end fill price weight sell nav".split()
        ).to_csv(
            out / (self.a + "_orders.csv.gz"),
            index=False,
            compression={"method": "gzip", "mtime": 0},
        )
