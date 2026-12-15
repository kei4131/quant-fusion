"""Frozen compact adapter. The original code stays in its own checkout."""

import sys, os, json, hashlib, subprocess, inspect
from pathlib import Path
import pandas as pd, numpy as np
from engine import require, price, command

HERE = Path(__file__).resolve().parent
A6 = HERE.parent
WS = A6.parents[1]
EXT = Path(os.environ.get("SELF_ROOT", WS / "Self-Evolving_Trader")).resolve()
CFG = json.loads((HERE / "config.json").read_text(encoding="utf8"))
sys.path[:0] = [str(EXT), str(A6)]
import run_self as old
from sim import config as C, data as D, prompt as long
from microstructure import tradeflow, profile, context


def dump(x):
    return json.dumps(
        x, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(",", ":")
    )


def digest(x):
    return hashlib.sha256(x.encode("utf8")).hexdigest()


def filehash(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def source(p):
    return digest(p.read_text(encoding="utf8"))


def manifest():
    require(Path(C.__file__).resolve().parent == EXT / "sim", "external path")
    rev = subprocess.check_output(
        ["git", "-C", str(EXT), "rev-parse", "HEAD"], text=True
    ).strip()
    require(rev == CFG["reference"], "wrong Self revision")
    external = {
        str(p.relative_to(EXT).as_posix()): source(p)
        for folder, pattern in [
            ("sim", "*.py"),
            ("microstructure", "*.py"),
            ("knowledge/seed", "*.txt"),
        ]
        for p in (EXT / folder).glob(pattern)
    }
    return dict(
        revision=rev,
        external=external,
        original_long=source(EXT / "sim/prompt.py"),
        historical_compact=digest(
            "".join(
                inspect.getsource(f)
                for f in (
                    old.build_compact_plan_prompt,
                    old.build_compact_decide_prompt,
                )
            )
        ),
        adapter=source(HERE / "protocol.py"),
        engine=source(HERE / "engine.py"),
        runner=source(HERE / "run.py"),
        config=source(HERE / "config.json"),
        schedule=source(A6 / "results/episode_schedule.json"),
        input_manifest=source(A6 / "results/data_manifest.json"),
        a6=source(A6 / "run_self.py"),
        v2=source(A6 / "patches/self_engine_v2.py"),
    )


def parse(raw, phase, atr):
    def unique(pairs):
        require(len(dict(pairs)) == len(pairs), "duplicate keys")
        return dict(pairs)

    obj = json.loads(
        raw,
        object_pairs_hook=unique,
        parse_constant=lambda x: require(False, "nonfinite"),
    )
    require(type(obj) == dict and obj.get("cycle") in C.CYCLES, "cycle")
    common = {"cycle", "upper", "lower", "reason"}
    require(isinstance(obj.get("reason"), str), "reason")
    require(
        all(price(obj.get(k)) for k in ("upper", "lower"))
        and obj["upper"] > obj["lower"],
        "zones",
    )
    if phase == "plan":
        require(set(obj) == common | {"skip"}, "plan keys")
        n = obj["skip"]
        require(type(n) == int and (n == 0 or 5 <= n <= 50), "skip")
        require(n or obj["upper"] - obj["lower"] >= 3 * atr, "width")
    else:
        fields = {"entry", "sl", "tp1", "tp2"}
        require(
            set(obj) == common | fields | {"side", "action", "flow_effect"}
            and isinstance(obj["flow_effect"], str),
            "decision keys",
        )
        require(
            all(
                type(obj[k]) in (float, int)
                and np.isfinite(float(obj[k]))
                and obj[k] >= 0
                for k in fields
            ),
            "levels",
        )
        a = obj["action"]
        if a in ("hold", "cancel"):
            require(
                obj["side"] == "" and not any(obj[k] for k in fields), "idle fields"
            )
        elif a == "modify":
            require(
                obj["side"] == ""
                and not obj["entry"]
                and not obj["sl"]
                and (obj["tp1"] or obj["tp2"]),
                "modify fields",
            )
        else:
            require(
                a in ("place_limit", "place_stop")
                and obj["side"] in ("buy", "sell")
                and all(obj[k] > 0 for k in fields),
                "placement",
            )
    return obj


def apply(b, obj, t, row, uid, ttl):
    a = obj["action"]
    kw = {}
    if a.startswith("place_"):
        kw = {k: obj[k] for k in ("side", "entry", "sl", "tp1", "tp2")}
        kw["kind"] = a[6:]
        a = "place"
    if a == "modify":
        kw = {k: obj[k] for k in ("tp1", "tp2") if obj[k]}
    command(b, a, t, float(row.close), uid, ttl=ttl, atr=float(row.atr), **kw)


def history(m, h, t):
    j = int(m.time.searchsorted(t - 900, side="right"))
    k = int(h.time.searchsorted(t - 3600, side="right"))
    x = m.iloc[max(0, j - 288) : j]
    y = h.iloc[max(0, k - 40) : k]
    require(
        len(x) == 288
        and len(y) == 40
        and int(x.time.iat[-1]) + 900 == t
        and int(y.time.iat[-1]) + 3600 == t // 3600 * 3600,
        "incomplete history",
    )

    def closed(cut, n=None):
        require(cut == t, "future request")
        return y.tail(n or len(y)).reset_index(drop=True)

    D.H1_PROVIDER = closed
    return x, y


def cards_at(cards, cut, cycle):
    rows = [z for z in cards if z["end"] < cut and z["cycle"] == cycle]
    return [
        z
        for positive in (True, False)
        for z in [w for w in rows if (w["delta_R"] > 0) == positive][
            -CFG["cards_per_sign"] :
        ]
    ]


def messages(x, state, phase, cards):
    x = x.reset_index(drop=True)
    t = int(x.time.iat[-1]) + 900
    flow = tradeflow.features(x, "15m")
    require(flow.get("available") and flow.get("as_of") == t, "stale/future flow")
    extra = context.describe(
        dict(flow=flow, profile=profile.from_frame(x), source="binance", age_s=0), phase
    )
    atr = float(x.atr.iat[-1])
    if phase == "plan":
        system, user = old.build_compact_plan_prompt(
            x.tail(200).reset_index(drop=True), 3 * atr, atr, extra
        )
        system += " skip为0或5至50的整数，始终给正数upper>lower与字符串reason。"
    else:
        selected = cards_at(cards, state["start"], state["cycle"])
        b = state["book"]

        def hide(d):
            return (
                {
                    k: v
                    for k, v in d.items()
                    if k not in ("submitted", "expires", "episode", "end")
                }
                if d
                else None
            )

        selected = [hide(z) for z in selected]
        visible = dict(
            order=hide(b["order"]),
            position=hide(b["pos"]),
            economics=state["ledger"],
            zone=state["plan"],
            bars_left=CFG["max_bars"] - state["step"],
        )
        system, user = old.build_compact_decide_prompt(
            x.tail(100).reset_index(drop=True),
            dump(visible),
            state["cycle"],
            dump(selected) if selected else "",
            3 * atr,
            atr,
            extra,
        )
        system = system.replace("，至少等于 tp1", "").replace(
            "buy或sell", "下单填buy或sell，其他为空字符串"
        )
        require(len(dump(selected)) < 12000, "card context")
        system = system.replace(
            '"reason":"简短理由"', '"reason":"简短理由","flow_effect":"none或简述影响"'
        )
        system += " cycle只允许极速上涨、极速下跌、上涨通道、下跌通道、震荡区间，不得写H1/M15。所有字段必填，flow_effect为字符串，无影响写none。hold/cancel的side为空字符串且四个价格全0。modify仅用于持仓止盈外延，side为空字符串，entry/sl及不改目标填0，半仓后只能延伸tp2。有挂单需先cancel方可另下。所有动作均需真实upper>lower>0。仅返回JSON。"
    return [dict(role="system", content=system), dict(role="user", content=user)]


def load(folder, cloud=False):
    a = CFG["asset"]
    ref = json.loads((A6 / "results/data_manifest.json").read_text(encoding="utf8"))[
        "assets"
    ][a]
    frames = []
    hashes = {}
    for key in ("M15", "H1", "funding"):
        path = folder / f"{a}_{key}.parquet"
        hashes[key] = filehash(path)
        require(
            cloud or hashes[key] == ref[key.lower() + "_sha256"],
            "unexpected local A6 input " + key,
        )
        df = pd.read_parquet(path)
        require(len(df) == ref[key.lower() + "_rows"], "rows")
        frames.append(df)
    m, h, f = frames
    for x, size in [(m, 900), (h, 3600)]:
        require(
            x.time.iat[0] == 1672531200 and (np.diff(x.time) == size).all(), "time grid"
        )
        require(
            np.isfinite(x[["open", "high", "low", "close", "tick_volume"]]).all().all(),
            "prices",
        )
        x["ema20"] = D._ema(x.close, 20)
        x["atr"] = D._atr(x, C.ATR_PERIOD)
    require(not m.is_gap_filled.any(), "gap-filled")
    for key in ["open", "high", "low", "close"]:
        v = m[key].to_numpy().reshape(-1, 4)
        agg = {"open": v[:, 0], "close": v[:, -1], "high": v.max(1), "low": v.min(1)}
        require(np.allclose(agg[key], h[key]), "H1 mismatch")
    require(
        np.isfinite(f.last_funding_rate).all()
        and (np.diff(f.time) == 28800).all()
        and (np.diff(f.calc_time) > 0).all()
        and np.max(abs(f.time * 1000 - f.calc_time)) < 30000,
        "funding grid",
    )
    return m, h, f, hashes
