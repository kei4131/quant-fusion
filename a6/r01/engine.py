"""V2-R01. Single linear perpetual unit, one trade per episode. No I/O."""

from copy import deepcopy
import math


def require(ok, why):
    if not ok:
        raise ValueError(why)


def price(x):
    return type(x) in (int, float) and math.isfinite(x) and x > 0


def book():
    return dict(
        order=None, pos=None, events=[], last=None, done=False, ids=[], ambiguity=[]
    )


def direction(side):
    require(side in ("buy", "sell"), "side")
    return 1 if side == "buy" else -1


def place(kind, side, entry, sl, tp1, tp2, ref, t, ttl, atr=0):
    d = direction(side)
    require(kind in ("limit", "stop", "market") and price(ref), "kind/ref")
    if kind == "market":
        entry = ref
    require(all(map(price, [entry, sl, tp1, tp2])), "positive finite prices")
    require(
        d * (entry - sl) > 0 and d * (tp1 - entry) > 0 and d * (tp2 - tp1) >= 0,
        "protective levels",
    )
    require(abs(tp1 - entry) + 1e-9 >= 3 * atr, "minimum TP distance")
    require(kind != "stop" or d * (entry - ref) > 0, "crossed stop")
    require(type(ttl) == int and ttl > 0, "expiry")
    risk = min(max(abs(entry - sl), abs(tp1 - entry) / 1.5), abs(tp1 - entry))
    stop = entry - d * risk
    require(price(stop), "adjusted stop")
    return dict(
        kind=kind,
        side=side,
        entry=entry,
        sl=stop,
        tp1=tp1,
        tp2=tp2,
        submitted=t,
        expires=t + ttl * 900000,
        marketable=kind == "limit" and d * (entry - ref) >= 0,
        requested_sl=sl,
        r0=risk,
    )


def command(b, action, t, ref, uid, ttl=80, atr=0, **args):
    require(not b["done"] and uid not in b["ids"], "closed or duplicate id")
    require(b["last"] is None or t == b["last"], "not current boundary")
    o, p = b["order"], b["pos"]
    if action in ("place", "replace"):
        require(not p and bool(o) == (action == "replace"), "wrong pending state")
        new = place(**args, ref=ref, t=t, ttl=ttl, atr=atr)
        if o:
            require(
                t < o["expires"]
                and o["side"] == new["side"]
                and o["kind"] == new["kind"],
                "invalid replacement",
            )
            new["expires"] = min(o["expires"], new["expires"])
            require(
                any(o[k] != new[k] for k in ("entry", "sl", "tp1", "tp2")), "unchanged"
            )
        b["order"] = new
    elif action == "cancel":
        require(o and not args, "nothing to cancel")
        b["order"] = None
    elif action == "modify":
        require(
            p and args and set(args) <= {"tp1", "tp2"}, "locked stop or no position"
        )
        d = direction(p["side"])
        for k, x in args.items():
            require(
                price(x) and d * (x - p[k]) > 0 and (k != "tp1" or p["qty"] == 1),
                "extension only",
            )
        require(
            d * (args.get("tp2", p["tp2"]) - args.get("tp1", p["tp1"])) >= 0,
            "target inversion",
        )
        p.update(args)
    else:
        require(action == "hold" and not args, "unknown action")
    b["ids"].append(uid)
    b["events"].append(
        dict(
            event=action,
            ms=t,
            uid=uid,
            order=deepcopy(b["order"]),
            position=deepcopy(p),
        )
    )


def economics(b, mark):
    require(price(mark), "mark")
    qty = realized = funding = turnover = 0.0
    r0 = actual = entry = 0.0
    for e in b["events"]:
        kind = e["event"]
        if kind == "funding":
            require(e["qty"] == qty and qty > 0, "funding inventory")
            funding += -d * e["mark"] * qty * e["rate"]
        elif kind == "entry":
            require(not entry, "single entry")
            qty = 1.0
            entry = e["px"]
            turnover = entry
            d = direction(e["side"])
            r0 = e["r0"]
            actual = e["actual_risk"]
        elif kind in ("sl", "tp1", "tp2", "timeout"):
            qty -= e["qty"]
            require(qty >= 0, "over-close")
            turnover += e["qty"] * e["px"]
            realized += d * e["qty"] * (e["px"] - entry)
    p = b["pos"]
    require(qty == (p["qty"] if p else 0), "quantity mismatch")
    floating = d * qty * (mark - entry) if qty else 0
    gross = realized + floating
    result = dict(
        realized=realized,
        unrealized=floating,
        gross=gross,
        funding=funding,
        turnover=turnover,
        remaining=qty,
        initial_risk=r0,
        actual_entry_risk=actual,
        stop_risk=qty * max(0, d * (entry - p["sl"])) if qty else 0,
        gross_R=gross / r0 if entry else None,
    )
    for bp in (0, 5, 12):
        fee = turnover * bp / 10000
        net = gross + funding - fee
        result[str(bp)] = dict(
            fee=fee,
            net=net,
            R=net / r0 if entry else None,
            net_bp=net / entry * 1e4 if entry else None,
        )
    return result


def _walk(b, bar, high_first, final):
    t = bar["time"] * 1000
    o, h, l, c = [bar[k] for k in ("open", "high", "low", "close")]
    require(
        all(map(price, [o, h, l, c])) and l <= min(o, c) <= max(o, c) <= h, "bad OHLC"
    )
    order = b["order"]
    if order:
        require(order["submitted"] <= t, "inactive")
        if t >= order["expires"]:
            b["events"].append(dict(event="expire", ms=t, order=order))
            b["order"] = None
    v = [o, h, l, c] if high_first else [o, l, h, c]

    def level():
        if b["order"]:
            a = b["order"]
            d = direction(a["side"])
            return [
                (
                    "entry",
                    a["entry"],
                    d if a["kind"] == "stop" else -d if a["kind"] == "limit" else 0,
                )
            ]
        if b["pos"]:
            p = b["pos"]
            d = direction(p["side"])
            k = "tp1" if p["qty"] == 1 else "tp2"
            return [("sl", p["sl"], -d), (k, p[k], d)]
        return []

    def fill(k, x, ms):
        if k == "entry":
            a = b["order"]
            b["order"] = None
            p = dict(a, filled=x, qty=1.0)
            b["pos"] = p
            b["events"].append(
                dict(
                    event=k,
                    ms=ms,
                    px=x,
                    qty=1.0,
                    side=a["side"],
                    kind=a["kind"],
                    r0=a["r0"],
                    actual_risk=max(0, direction(a["side"]) * (x - a["sl"])),
                    gap=x - a["entry"],
                )
            )
        else:
            p = b["pos"]
            q = 0.5 if k == "tp1" else p["qty"]
            p["qty"] -= q
            b["events"].append(dict(event=k, ms=ms, px=x, qty=q))
            if not p["qty"]:
                b["pos"] = None
                b["done"] = True

    # Gap, including newly activated brackets already crossed at open.
    while True:
        k = next((k for k, z, d in level() if d * (o - z) >= 0), None)
        if not k:
            break
        fill(k, o, t)
    for i, (a, z) in enumerate(zip(v, v[1:])):
        cursor = a
        while a != z:
            hit = next(
                (
                    (k, y)
                    for k, y, d in level()
                    if d * (cursor - y) <= 0 and d * (z - y) >= 0 and d * (z - a) > 0
                ),
                None,
            )
            if not hit:
                break
            k, cursor = hit
            fill(k, cursor, t + min(899999, int(300000 * (i + (cursor - a) / (z - a)))))
            # TP2 at TP1, even at a turning point
            if k == "tp1" and b["pos"]["tp2"] == cursor:
                fill("tp2", cursor, b["events"][-1]["ms"])
    if final and b["pos"]:
        fill("timeout", c, t + 899999)
    if b["order"] and (final or b["order"]["expires"] <= t + 900000):
        b["events"].append(dict(event="expire", ms=t + 900000, order=b["order"]))
        b["order"] = None
    b["last"] = t + 900000
    if final:
        b["done"] = True


def advance(b, bar, settlements=(), final=False):
    """Funding is processed before fills at equal timestamps. No future mark data."""
    t = bar["time"] * 1000
    require(not b["done"] and b["last"] in (None, t), "closed or discontinuous")

    def branch(high):
        new = deepcopy(b)
        new["events"] = []
        _walk(new, bar, high, final)
        trades = new["events"]
        p = b["pos"]
        q = p["qty"] if p else 0
        side = p["side"] if p else None
        merged = []
        j = 0
        last = t - 1
        for ms, rate, mark in settlements:
            require(
                last < ms < t + 900000 and math.isfinite(rate) and price(mark),
                "bad settlement",
            )
            last = ms
            while j < len(trades) and trades[j]["ms"] < ms:
                e = trades[j]
                merged.append(e)
                j += 1
                if e["event"] == "entry":
                    side = e["side"]
                    q = 1.0
                elif "qty" in e:
                    q -= e["qty"]
            if q:
                merged.append(
                    dict(
                        event="funding",
                        ms=ms,
                        rate=rate,
                        mark=mark,
                        qty=q,
                        side=side,
                        cash=-direction(side) * q * rate * mark,
                    )
                )
        new["events"] = merged + trades[j:]
        return new

    main, alt = branch(False), branch(True)

    def signature(events):
        return [{k: v for k, v in e.items() if k != "ms"} for e in events]

    if main["events"] != alt["events"]:
        main["ambiguity"].append(
            dict(
                t=t,
                economic=signature(main["events"]) != signature(alt["events"]),
                alternative=alt["events"],
                position=alt["pos"],
                order=alt["order"],
            )
        )
    main["events"] = b["events"] + main["events"]
    b.update(main)
    return economics(b, bar["close"])
