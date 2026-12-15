"""A6-2 V1 Fixed-Decision Economic Replay & Divergence Auditor.

Reads saved V0 episodes (exact frozen AI BarDecisions & ZonePlans), and replays
them through honest V2 execution rules + real Binance USD-M perpetual futures funding
+ stratified fee regimes (0 / 5 / 12 / hybrid bp).

Explicitly marks every episode where V1 execution diverges from V0 state
(e.g., crossed stop rejected, fill bar shifted, exit bar shifted) as
`state_diverged = True` (non-equivalent counterfactual diagnostic, NOT pretending
frozen V0 AI decisions remained valid for the altered state!).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

A6_DIR = Path(__file__).resolve().parent
WS_ROOT = A6_DIR.parent.parent
SELF_ROOT = WS_ROOT / "Self-Evolving_Trader"
CACHE_DIR = WS_ROOT / "cache" / "perp"
RUNS_DIR = WS_ROOT / "cache" / "a6_runs"
RESULTS_DIR = A6_DIR / "results"

for p in [str(SELF_ROOT), str(A6_DIR)]:
    if p not in sys.path:
        sys.path.insert(0, p)

from sim import config as C, rules
from sim.engine import Order, Position, EpisodeState, _apply_decision
from patches.self_engine_v2 import (
    compute_trade_economics,
    entry_bar_exit_v2,
    exit_hit_v2,
    fill_price_v2,
)


def audit_v0_arm(arm_name: str, symbol: str = "BTCUSDT") -> pd.DataFrame:
    df = pd.read_parquet(CACHE_DIR / f"{symbol}_M15.parquet")
    fdf = pd.read_parquet(CACHE_DIR / f"{symbol}_funding.parquet").sort_values("time")
    fund_times = fdf["time"].astype(np.int64).values
    fund_rates = fdf["last_funding_rate"].astype(np.float64).values

    ep_dir = RUNS_DIR / arm_name / "episodes"
    ep_files = sorted(ep_dir.glob("*.json"))
    rows = []

    for ef in ep_files:
        ep = json.loads(ef.read_text(encoding="utf-8"))
        ep_id = ep["episode_id"]
        steps = ep["steps"]

        # Extract V0 facts
        v0_filled = next((s for s in steps if (s.get("decision") or {}).get("action") == "filled"), None)
        v0_exit = next((s for s in steps if (s.get("decision") or {}).get("action") == "auto_exit"), None)
        v0_R = ep.get("result_R")
        v0_outcome = ep.get("outcome", "")

        # Check V0 entry anomalies directly
        v0_entry_outside_bar = False
        v0_entry_gap_fav = False
        v0_sl_gap = False
        v0_crossed_stops = 0
        v0_marketable_limits = 0

        # Map bar_index -> frozen V0 AI decision (excluding filled/auto_exit)
        frozen_decs = {}
        for s in steps:
            if "decision" not in s or "bar_index" not in s:
                continue
            act = s["decision"]["action"]
            if act in ("filled", "auto_exit"):
                continue
            bi = int(s["bar_index"])
            frozen_decs[bi] = s["decision"]
            # Check submission-time crossing
            bar_close = float(s["bar"][3])
            d = s["decision"]
            if act == "place_stop":
                if (d.get("side") == "buy" and float(d.get("entry") or 0) <= bar_close) or (
                    d.get("side") == "sell" and float(d.get("entry") or 0) >= bar_close
                ):
                    v0_crossed_stops += 1
            elif act == "place_limit":
                if (d.get("side") == "buy" and float(d.get("entry") or 0) >= bar_close) or (
                    d.get("side") == "sell" and float(d.get("entry") or 0) <= bar_close
                ):
                    v0_marketable_limits += 1

        if v0_filled is not None:
            o, h, l, c = v0_filled["bar"]
            fpx = float((v0_filled.get("extra") or {}).get("filled_at") or 0)
            if fpx < l - 1e-9 or fpx > h + 1e-9:
                v0_entry_outside_bar = True
            side_v0 = (v0_filled.get("position") or {}).get("side", "")
            if (side_v0 == "buy" and o > fpx) or (side_v0 == "sell" and o < fpx):
                v0_entry_gap_fav = True

        if v0_exit is not None and (v0_exit.get("extra") or {}).get("outcome") == "止损":
            o, h, l, c = v0_exit["bar"]
            epx = float((v0_exit.get("extra") or {}).get("exit") or 0)
            side_v0 = (v0_exit.get("position") or {}).get("side", "")
            if (side_v0 == "buy" and o < epx) or (side_v0 == "sell" and o > epx):
                v0_sl_gap = True

        # Replay frozen V0 decisions on honest V1 engine over the episode bar span
        bar_indices = sorted({int(s["bar_index"]) for s in steps if "bar_index" in s})
        st = EpisodeState()
        tp1_box: list[int] = []
        v1_filled_bar = None
        v1_fill_px = None
        v1_fill_note = ""
        v1_planned_entry = None
        v1_order_kind = ""
        v1_entry_time = None
        v1_exit_bar = None
        v1_exit_px = None
        v1_outcome = ""
        v1_rejected_crossed = 0
        state_diverged = False
        diverge_reasons = []

        if bar_indices:
            b_start = min(bar_indices)
            b_end = min(len(df) - 1, max(bar_indices) + 1)
            for j in range(b_start, b_end + 1):
                bar = df.iloc[j]
                t_bar = int(bar["time"])
                if st.position is not None:
                    done, epx, outc = exit_hit_v2(st.position, bar, t_bar, tp1_time_box=tp1_box)
                    if done:
                        v1_exit_bar, v1_exit_px, v1_outcome = j, epx, outc
                        break
                if st.position is None and st.pending is not None:
                    o = st.pending
                    filled, fpx, fnote = fill_price_v2(o, bar)
                    if filled:
                        v1_filled_bar = j
                        v1_fill_px = fpx
                        v1_fill_note = fnote
                        v1_planned_entry = o.entry
                        v1_order_kind = o.kind
                        v1_entry_time = t_bar
                        buy = o.side == "buy"
                        if (buy and fpx <= o.sl) or (not buy and fpx >= o.sl):
                            st.risk = abs(o.entry - o.sl)
                            st.position = Position(o.side, fpx, o.sl, o.tp1, o.tp2, initial_risk=st.risk)
                            st.pending = None
                            v1_exit_bar, v1_exit_px, v1_outcome = j, fpx, "止损"
                            break
                        st.risk = abs(fpx - o.sl)
                        st.position = Position(o.side, fpx, o.sl, o.tp1, o.tp2, initial_risk=st.risk)
                        st.pending = None
                        done, epx, outc = entry_bar_exit_v2(st.position, o, bar, t_bar, tp1_time_box=tp1_box)
                        if done:
                            v1_exit_bar, v1_exit_px, v1_outcome = j, epx, outc
                            break
                        continue

                if j in frozen_decs:
                    d = frozen_decs[j]
                    act = d["action"]
                    sub_close = float(bar["close"])
                    if act == "place_stop" and st.position is None:
                        if (d["side"] == "buy" and d["entry"] <= sub_close) or (
                            d["side"] == "sell" and d["entry"] >= sub_close
                        ):
                            v1_rejected_crossed += 1
                            state_diverged = True
                            diverge_reasons.append(f"bar{j}_rejected_crossed_stop")
                            continue
                    if act in ("place_stop", "place_limit") and st.position is None:
                        try:
                            sl, tp1, tp2 = rules.enforce(d["side"], d["entry"], d["sl"], d["tp1"], d["tp2"])
                            st.pending = Order("stop" if act == "place_stop" else "limit", d["side"], d["entry"], sl, tp1, tp2)
                        except rules.RuleError:
                            pass
                    elif act == "cancel":
                        st.pending = None
                    elif act == "modify" and st.position is not None:
                        from sim.engine import BarDecision
                        bd = BarDecision(
                            action="modify", side=d.get("side", ""), entry=0.0, sl=0.0,
                            tp1=float(d.get("tp1") or 0.0), tp2=float(d.get("tp2") or 0.0),
                        )
                        _apply_decision(bd, st)

            # Timeout if still open at end of frozen horizon
            if st.position is not None and v1_exit_px is None:
                v1_exit_bar = b_end
                v1_exit_px = float(df.iloc[b_end]["close"])
                v1_outcome = "超时平仓"

        # Check divergence vs V0 fill/exit bars
        v0_fill_bar = int(v0_filled["bar_index"]) if v0_filled is not None else None
        v0_exit_bar = int(v0_exit["bar_index"]) if v0_exit is not None else None
        if v1_filled_bar != v0_fill_bar:
            state_diverged = True
            diverge_reasons.append(f"fill_bar:{v0_fill_bar}->{v1_filled_bar}")
        if v1_exit_bar != v0_exit_bar and (v1_filled_bar is not None or v0_fill_bar is not None):
            state_diverged = True
            diverge_reasons.append(f"exit_bar:{v0_exit_bar}->{v1_exit_bar}")
        if v1_fill_px is not None and v0_filled is not None:
            v0_fpx = float((v0_filled.get("extra") or {}).get("filled_at") or 0)
            if abs(v1_fill_px - v0_fpx) > 1e-6:
                state_diverged = True
                diverge_reasons.append(f"fill_px:{v0_fpx:.2f}->{v1_fill_px:.2f}")

        econ = {}
        if st.position is not None and v1_exit_px is not None and v1_entry_time is not None:
            exit_time = int(df.iloc[v1_exit_bar]["time"]) + C.BASE_TF_SEC
            econ = compute_trade_economics(
                side=st.position.side,
                order_kind=v1_order_kind,
                planned_entry=v1_planned_entry,
                actual_entry=st.position.entry,
                sl=st.position.sl,
                tp1=st.position.tp1,
                tp2=st.position.tp2,
                half_closed=st.position.half_closed,
                exit_px=v1_exit_px,
                outcome=v1_outcome,
                entry_time=v1_entry_time,
                exit_time=exit_time,
                tp1_time=tp1_box[0] if tp1_box else None,
                fund_times=fund_times,
                fund_rates=fund_rates,
            )

        rows.append({
            "episode_id": ep_id,
            "v0_outcome": v0_outcome,
            "v0_traded": v0_filled is not None,
            "v0_R": round(float(v0_R), 6) if v0_R is not None else None,
            "v0_crossed_stops_submitted": v0_crossed_stops,
            "v0_marketable_limits_submitted": v0_marketable_limits,
            "v0_entry_outside_bar": v0_entry_outside_bar,
            "v0_entry_gap_fav": v0_entry_gap_fav,
            "v0_sl_gap": v0_sl_gap,
            "v1_traded": bool(econ),
            "v1_outcome": v1_outcome if econ else ("未成交/被拒" if v0_filled is not None else v0_outcome),
            "v1_rejected_crossed": v1_rejected_crossed,
            "v1_state_diverged": state_diverged,
            "v1_diverge_reasons": ";".join(diverge_reasons),
            "v1_gross_R": econ.get("gross_R_actual"),
            "v1_net_0bp_R": econ.get("net_0bp_R"),
            "v1_net_5bp_R": econ.get("net_5bp_R"),
            "v1_net_12bp_R": econ.get("net_12bp_R"),
            "v1_net_hybrid_R": econ.get("net_hybrid_R"),
            "v1_gross_ret_bps": econ.get("gross_ret_bps"),
            "v1_funding_bps": econ.get("funding_bps"),
            "v1_net_0bp_bps": econ.get("net_0bp_bps"),
            "v1_net_5bp_bps": econ.get("net_5bp_bps"),
            "v1_net_12bp_bps": econ.get("net_12bp_bps"),
            "v1_net_hybrid_bps": econ.get("net_hybrid_bps"),
            "v1_entry_slip_bps": econ.get("entry_slip_bps"),
        })

    out_df = pd.DataFrame(rows)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = RESULTS_DIR / f"v1_audit_{arm_name}.csv"
    out_df.to_csv(out_path, index=False)
    print(f"Saved V1 audit for {arm_name} ({len(out_df)} episodes) -> {out_path}")
    traded_v0 = out_df[out_df["v0_traded"]]
    traded_v1 = out_df[out_df["v1_traded"]]
    print(
        f"  V0 traded={len(traded_v0)} mean_R={traded_v0['v0_R'].mean() if len(traded_v0) else None} | "
        f"entry_outside_bar={int(out_df['v0_entry_outside_bar'].sum())} crossed_stops_sub={int(out_df['v0_crossed_stops_submitted'].sum())} | "
        f"V1 traded={len(traded_v1)} diverged={int(out_df['v1_state_diverged'].sum())} "
        f"v1_0bp_R={traded_v1['v1_net_0bp_R'].mean() if len(traded_v1) else None} "
        f"v1_5bp_R={traded_v1['v1_net_5bp_R'].mean() if len(traded_v1) else None}"
    )
    return out_df


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True)
    ap.add_argument("--symbol", default="BTCUSDT")
    a = ap.parse_args()
    audit_v0_arm(a.arm, a.symbol)
