"""UTC minutes. Orders reserve at s, buy during j, cash from scheduled close available at e."""

from pathlib import Path
from dataclasses import dataclass
import numpy as np
import pandas as pd
from scipy.optimize import brentq
from functools import lru_cache
import heapq

out = Path("a2/results")
T = 1052640


@dataclass
class Order:
    asset: str
    s: int
    cancel: int
    legs: list
    score: float
    risk: float
    chase: float = 0.0

    @property
    def end(self):
        return max([leg[3] for leg in self.legs] or [self.cancel])


class Market:
    def __init__(self, asset):
        self.asset = asset
        self.full = pd.read_pickle(f"cache/{asset}.pkl")
        self.f = self.full.query("t>='2024'").reset_index(drop=True)
        self.x = {k: v.to_numpy() for k, v in self.f.items()}
        self.o, self.h, self.l, self.c = np.load("cache/" + asset + ".npy").T
        self.value = np.zeros(len(self.f))

    def plans(
        self,
        mask,
        depth=0.5,
        wait=3,
        hold=24,
        exit="time",
        mode="fixed",
        delay=1,
        bp=5,
        score=None,
        **kwargs,
    ):
        x = self.x
        if score is None:
            score = self.value
        orders = []
        for i in np.flatnonzero(np.asarray(mask) & x["usable"]):
            s = (i + 1) * 60
            if s + (wait + hold) * 60 > T:
                continue
            ref = x["c"][i]
            atr = x["atr"][i]
            risk = x["risk"][i]
            w = wait if mode != "flex" else (1 if risk > 0 else 4)
            stop = s + w * 60
            if stop + hold * 60 > T:
                continue
            b = s + delay
            filled = []
            chase = 0.0

            def limit(p, j, k, weight):
                touched = self.l[j:k] < p * (1 - bp / 1e4)
                if touched.any():
                    filled.append((j + int(touched.argmax()), p, weight))

            if mode == "market":
                filled.append((b, self.o[b], 1.0))
            elif mode == "dynamic":
                for j in range(b, stop, 30):
                    limit(
                        min(ref, self.c[j - 1]) - depth * atr, j, min(j + 30, stop), 1.0
                    )
                    if filled:
                        break
            elif mode in ["split", "partial"]:
                if mode == "split":
                    for level in [depth - 0.15, depth + 0.15]:
                        limit(ref - level * atr, b, stop, 0.5)
                else:
                    # A deterministic partial-fill sensitivity, no claim about actual queue.
                    p = ref - depth * atr
                    limit(p, b, stop, 0.5)
                    if filled:
                        limit(p, filled[0][0] + 1, stop, 0.5)
            else:
                dep = (
                    np.clip(depth + 0.25 * risk, 0.15, 0.9) if mode == "flex" else depth
                )
                limit(ref - dep * atr, b, stop, 1.0)
                if not filled and (
                    mode == "fallback"
                    or (mode == "capped" and self.c[stop - 1] <= ref + 0.5 * atr)
                    or (mode == "value" and self.expiry[i] > 0)
                ):
                    chase = self.o[stop] / ref - 1
                    filled.append((stop, self.o[stop], 1.0))
            legs = []
            if filled:
                first = min(t for t, p, wgt in filled)
                length = hold
                if exit == "vol" and risk > 0.15:
                    length = 12
                if exit == "adaptive":
                    length = 12 if risk > 0.15 else (36 if risk < -0.10 else 24)
                end = (first // 60 + length) * 60
                if end > T:
                    continue
                if exit in ["trend", "protect", "recover"]:
                    peak = ref
                    for j in range(first // 60, end // 60 - 1):
                        close = x["c"][j]
                        peak = max(peak, close)
                        if (
                            (exit == "trend" and x["trend"][j] <= 0)
                            or (
                                exit == "protect"
                                and peak > ref + 2 * atr
                                and close < peak - 1.5 * atr
                            )
                            or (exit == "recover" and x["pos"][j] > 1)
                        ):
                            end = (j + 1) * 60
                            break
                for j, p, frac in filled:
                    if j >= end:
                        continue
                    if exit == "scale":
                        mid = (first // 60 + hold // 2) * 60
                        legs.append((j, p, frac / 2, mid, self.c[mid - 1]))
                        frac /= 2
                    sell = (
                        self.o[end]
                        if exit in ["trend", "protect", "recover"]
                        and end < (first // 60 + length) * 60
                        else self.c[end - 1]
                    )
                    legs.append((j, p, frac, end, sell))
                stop = min(stop, end)
            orders.append(
                Order(self.asset, s, stop, legs, float(score[i]), risk, chase)
            )
        return orders


def choose(orders):
    last = 0
    book = []
    for o in orders:
        if o.s >= last:
            book.append(o)
            last = o.end
    return book


def evaluate(book, market, details=False):
    trades = [o for o in book if o.legs]
    w = np.array([sum(z[2] for z in o.legs) for o in trades])
    mult = np.array([sum(z[2] * z[4] / z[1] for z in o.legs) for o in trades])

    def net(b):
        return mult * (10000 - b) / (10000 + b) - w

    def total(b):
        return np.expm1(np.log1p(net(b)).sum())

    r = net(12)
    equity = 1.0
    peak = 1.0
    dd = 0.0
    used = reserved = 0.0
    daily = np.zeros(T + 1) if details else None
    events = []
    for o in book:
        reserved += (1 - sum(z[2] for z in o.legs)) * (o.cancel - o.s)
        if not o.legs:
            continue
        if details:
            marks = np.ones(o.end - o.s)
        for j, p, q, e, y in o.legs:
            used += q * (e - j)
            reserved += q * (j - o.s)
            if details:
                marks[j - o.s : e - o.s - 1] += q * (
                    market.c[j : e - 1] / p / 1.0012 - 1
                )
                marks[e - o.s - 1 :] += q * (y / p * 0.9988 / 1.0012 - 1)
        if details:
            daily[o.s : o.end] = equity * np.diff(np.r_[1, marks])
            equity *= marks[-1]
    nav = 1 + np.cumsum(daily[:-1]) if details else np.r_[1, np.cumprod(1 + r)]
    dd = (nav / np.maximum.accumulate(np.maximum(nav, 1)) - 1).min()
    if details:
        assert abs(nav[-1] - 1 - total(12)) < 1e-8
    row = dict(
        orders=len(book),
        n=len(r),
        usage=used / T,
        reserved=reserved / T,
        dd=dd,
        **{f"r{b}": total(b) for b in [0, 5, 12, 20]},
    )
    if len(r):
        row.update(
            be=brentq(total, -2000, 2000),
            mean_bp=r.mean() * 1e4,
            win=(r > 0).mean(),
            worst=r.min(),
            drop3=np.prod(1 + np.sort(r)[:-3]) - 1,
        )
    if details:
        row.update(y24=nav[527039] - 1, y25=nav[-1] / nav[527039] - 1)
    return row, nav


def ledger(name, book):
    for o in book:
        for j, p, q, e, y in o.legs or [(None, None, 0, o.cancel, None)]:
            yield [name, o.asset, o.s, o.cancel, j, p, q, e, y, o.chase, o.score]


columns = "name asset signal cancel fill price weight end sell chase value".split()


def save(rows, file):
    pd.DataFrame(rows).to_csv(
        out / (file + ".csv.gz"),
        index=False,
        compression={"method": "gzip", "mtime": 0},
    )
