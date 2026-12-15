from common import *

root = W / "PA_Agent"
sys.path.insert(0, str(root))
from pa_agent.ai.local_cycle_forecast import derive_forecast
from pa_agent.data.snapshot import take_snapshot_from_bars
from pa_agent.data.base import KlineBar
from pa_agent.ai.router import route_strategy_files
from pa_agent.ai.json_validator import JsonValidator, Ok, coalesce_model_json_text
from sklearn.metrics import roc_auc_score


def public():
    v = JsonValidator()
    rows = []
    for f in sorted(root.glob("research/*/*/*/record.json")):
        d = json.loads(f.read_bytes())
        x = d["stage1_diagnosis"]
        decision = d["stage2_decision"]["decision"]
        files = route_strategy_files(x)
        row = dict(
            run=f.parent.name,
            sha256=sha(f),
            symbol=d["meta"]["symbol"],
            cycle=x["cycle_position"],
            direction=x["direction"],
            order=decision["order_direction"],
            order_type=decision["order_type"],
            gated=bool(d["stage2_decision"].get("gate_shortcircuited")),
            routed=len(files),
            saved=len(d["strategy_files_used"]),
            same=files == d["strategy_files_used"],
        )
        frame = take_snapshot_from_bars(
            [KlineBar(**b) for b in d["kline_data"]],
            sum(b["closed"] for b in d["kline_data"]),
            row["symbol"],
            d["meta"]["timeframe"],
        )
        row["local"] = derive_forecast(frame)["current_cycle"]
        for stage in ["stage1", "stage2"]:
            r = d[stage + "_response"]
            if not r:
                continue
            raw = coalesce_model_json_text(r["content"], r.get("reasoning_content"))
            row[stage + "_model"] = r["model"]
            for relaxed in [False, True]:
                p = v.validate(
                    stage,
                    raw,
                    decision_stance=d["meta"].get("decision_stance"),
                    kline_frame=frame,
                    stage1_json=x if stage == "stage2" else None,
                    relaxed=relaxed,
                )
                k = stage + ("_relaxed" if relaxed else "_strict")
                row[k] = isinstance(p, Ok)
                if isinstance(p, Ok):
                    row[k + "_agree"] = (
                        p.obj.get("cycle_position") == row["cycle"]
                        and p.obj.get("direction") == row["direction"]
                        if stage == "stage1"
                        else all(
                            field in p.obj["decision"]
                            and p.obj["decision"][field] == decision[field]
                            for field in [
                                "order_type",
                                "order_direction",
                                "entry_price",
                                "stop_loss_price",
                                "take_profit_price",
                                "take_profit_price_2",
                            ]
                        )
                    )
        rows.append(row)
    pd.DataFrame(rows).to_csv(R / "pa_public.csv", index=False)


def diagnostic():
    rows = []
    for a in coins:
        d = bars(a).values
        warm = pd.read_pickle(f"cache/{a}.pkl").tail(100)[list("tohlcv")]
        warm.t = warm.t.astype("int64") // 10**9
        data = np.vstack([warm.values, d])
        for period, offset in [("history", 0), ("evaluation", 17544)]:
            df = pd.read_csv(f"a3/results/{period}_signals.csv.gz")
            for r in df[(df.a == a) & df.key.isin(["E1", "B2", "S3"])].itertuples():
                i = int(r.s // 60) + offset + 100
                assert r.s % 60 == 0
                k = [
                    KlineBar(j + 1, t * 1000, *ohlcv)
                    for j, (t, *ohlcv) in enumerate(data[i - 90 : i][::-1])
                ]
                f = take_snapshot_from_bars(
                    k, 40, a, "1h", now_ms=int(k[0].ts_open + 3600000)
                )
                diag = derive_forecast(f)
                cycle = diag["current_cycle"]
                direction = diag["next_bar_prediction"]["direction"]
                route = route_strategy_files(
                    dict(cycle_position=cycle, direction=direction)
                )
                rows.append(
                    dict(
                        asset=a,
                        period=period,
                        hour=i - 100,
                        math=(
                            "up" if r.trend > 2 else "down" if r.trend < -2 else "range"
                        ),
                        cycle=cycle,
                        direction=direction,
                        files=len(route),
                        filled=r.j >= 0,
                        recovery=r.recovery24,
                        realized=r.sell / r.p - 1 if r.j >= 0 else None,
                    )
                )
    df = pd.DataFrame(rows)
    df.to_csv(R / "pa_events.csv", index=False)
    df.groupby(["asset", "period", "cycle", "direction"]).agg(
        n=("filled", "size"),
        fill=("filled", "mean"),
        recovery=("recovery", "mean"),
        gross=("realized", "mean"),
    ).to_csv(R / "pa_slices.csv")
    results = []
    for a, g in df.dropna(subset=["recovery"]).groupby("asset"):
        tr = g[(g.period == "history") & (g.hour + 24 < 17544)]
        te = g[g.period == "evaluation"]
        for field in ["math", "cycle", "direction", ["cycle", "direction"]]:
            key = lambda d: (
                d[field].agg("/".join, axis=1) if isinstance(field, list) else d[field]
            )
            for target in ["recovery", "filled"]:
                y = (tr[target] > 0).astype(float)
                m = y.groupby(key(tr)).agg(["sum", "size"])
                score = (
                    key(te)
                    .map((m["sum"] + 10 * y.mean()) / (m["size"] + 10))
                    .fillna(y.mean())
                )
                z = (te[target] > 0).astype(float)
                results.append(
                    dict(
                        asset=a,
                        field=str(field),
                        target=target,
                        n=len(z),
                        base=z.mean(),
                        auc=roc_auc_score(z, score),
                        brier=np.mean((z - score) ** 2),
                        train_constant=np.mean((z - y.mean()) ** 2),
                    )
                )
    pd.DataFrame(results).to_csv(R / "pa_transfer.csv", index=False)


public()
diagnostic()
