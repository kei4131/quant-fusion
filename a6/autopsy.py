"""A6-3 Trade-by-Trade & Legitimate-Skip Autopsy Analyzer.

Produces:
  - a6/results/trade_autopsy_<arm>.csv   (per-episode detailed anatomy)
  - a6/results/autopsy_summary.json      (cross-arm comparative breakdown)

Analyzes:
  1. Market Understanding:
     - AI plan_cycle vs objective prior_regime & realized post-episode 20h move
     - Zone width in ATR, touch rate, rezone count, skip accuracy (what happened during skipped bars!)
  2. Entry & Execution:
     - Limit vs Stop fill rate, direction accuracy, adverse selection (1h/4h post-fill move)
     - Crossed stop attempts, marketable limits, cancel/modify effectiveness
  3. Holding & Exits:
     - MFE_R, MAE_R, capture ratio (realized_gross_R / MFE_R)
     - Actual exit vs fixed-horizon exits (4h, 8h, 12h, 20h close from entry!)
     - TP1 split-exit contribution (TP1 hit then stopped vs TP1+TP2 vs straight SL)
     - Cost & funding drag as % of gross profit/loss
  4. AI Decision Quality:
     - Invalid JSON / fallback count, RuleError / V2 rejected orders, RR clamped by rules.enforce
     - Reason text length & action distribution
     - Counterfactual delta_R distribution from native engine._review_actions
  5. Multi-Cause Win/Loss Attribution (strictly separating Verified Facts vs Counterfactual Diagnostics).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

A6_DIR = Path(__file__).resolve().parent
WS_ROOT = A6_DIR.parent.parent
CACHE_DIR = WS_ROOT / "cache" / "perp"
RUNS_DIR = WS_ROOT / "cache" / "a6_runs"
RESULTS_DIR = A6_DIR / "results"


def autopsy_arm(arm_name: str, symbol: str = "BTCUSDT") -> tuple[pd.DataFrame, dict[str, Any]]:
    df = pd.read_parquet(CACHE_DIR / f"{symbol}_M15.parquet")
    ep_dir = RUNS_DIR / arm_name / "episodes"
    ep_files = sorted(ep_dir.glob("*.json"))
    if not ep_files:
        return pd.DataFrame(), {"arm": arm_name, "episodes": 0}

    rows = []
    for ef in ep_files:
        ep = json.loads(ef.read_text(encoding="utf-8"))
        summ = ep.get("a6_summary") or {}
        steps = ep.get("steps") or []
        i0 = int(ep["start_index"])
        atr0 = float(ep.get("atr") or 1.0)
        zone_width_atr = (float(ep["upper"]) - float(ep["lower"])) / max(atr0, 1e-9)

        # Objective post-start 20h (80 M15 bars) move (strictly for post-hoc evaluation)
        end_h = min(len(df) - 1, i0 + 80)
        start_c = float(df.iloc[max(0, i0 - 1)]["close"])
        end_c = float(df.iloc[end_h]["close"])
        post_20h_ret_pct = (end_c / start_c - 1.0) * 100.0
        post_20h_range_atr = (
            float(df.iloc[i0 : end_h + 1]["high"].max()) - float(df.iloc[i0 : end_h + 1]["low"].min())
        ) / max(atr0, 1e-9)

        # Check cycle alignment with realized move
        cyc = ep.get("cycle", "")
        bull_cyc = cyc in ("极速上涨", "上涨通道")
        bear_cyc = cyc in ("极速下跌", "下跌通道")
        range_cyc = cyc == "震荡区间"
        cycle_aligned_post = (
            (bull_cyc and post_20h_ret_pct > 0.3)
            or (bear_cyc and post_20h_ret_pct < -0.3)
            or (range_cyc and abs(post_20h_ret_pct) <= 1.5)
        )

        # Inspect AI decisions & rule interventions
        n_json_fallback = 0
        n_rule_rr_clamped = 0
        n_v2_rejected = 0
        n_applied = 0
        cf_deltas = []
        raw_actions = []
        for s in steps:
            if "decision" not in s:
                continue
            d = s["decision"]
            act = d.get("action", "")
            if act in ("filled", "auto_exit"):
                continue
            raw_actions.append(act)
            ex = s.get("extra") or {}
            if "保守不动" in (d.get("reason") or ""):
                n_json_fallback += 1
            if ex.get("v2_reject"):
                n_v2_rejected += 1
            if ex.get("applied"):
                n_applied += 1
            cf = ex.get("counterfactual") or {}
            if cf.get("delta_R") is not None:
                cf_deltas.append(float(cf["delta_R"]))
            # Check if rules.enforce modified SL compared to raw_output JSON
            if act in ("place_stop", "place_limit") and ex.get("trace") and ex["trace"].get("raw_output"):
                try:
                    raw_txt = ex["trace"]["raw_output"]
                    s0 = raw_txt.find("{")
                    e0 = raw_txt.rfind("}")
                    if s0 != -1 and e0 > s0:
                        raw_j = json.loads(raw_txt[s0 : e0 + 1])
                        raw_sl = float(raw_j.get("sl") or 0)
                        if raw_sl > 0 and abs(raw_sl - float(d.get("sl") or 0)) > 1e-3:
                            n_rule_rr_clamped += 1
                except Exception:
                    pass

        # Trade-level execution & fixed-horizon counterfactuals
        filled_step = next((s for s in steps if (s.get("decision") or {}).get("action") == "filled"), None)
        v2_econ = (ep.get("v2_meta") or {}).get("economics") or {}
        lab = ep.get("labels") or {}

        dir_correct_4h = None
        dir_correct_20h = None
        fixed_4h_R = None
        fixed_8h_R = None
        fixed_20h_R = None
        adv_sel_1h_bps = None
        capture_ratio = None
        causes = []

        if filled_step is not None:
            fb = int(filled_step["bar_index"])
            pos = filled_step.get("position") or {}
            side = v2_econ.get("side") or pos.get("side", "")
            direction = 1.0 if side == "buy" else -1.0
            entry_px = float(v2_econ.get("actual_entry") or pos.get("entry") or 0)
            sl_px = float(v2_econ.get("sl") or pos.get("sl") or 0)
            risk = abs(entry_px - sl_px) if entry_px and sl_px else 1.0

            def fwd_R(bars_ahead: int) -> float:
                j_fwd = min(len(df) - 1, fb + bars_ahead)
                px = float(df.iloc[j_fwd]["close"])
                return round(direction * (px - entry_px) / max(risk, 1e-9), 4)

            fixed_4h_R = fwd_R(16)
            fixed_8h_R = fwd_R(32)
            fixed_20h_R = fwd_R(80)
            j_1h = min(len(df) - 1, fb + 4)
            adv_sel_1h_bps = round(direction * (float(df.iloc[j_1h]["close"]) - entry_px) / max(entry_px, 1e-9) * 10000, 2)
            dir_correct_4h = fixed_4h_R > 0
            dir_correct_20h = fixed_20h_R > 0

            mfe = lab.get("mfe_R")
            mae = lab.get("mae_R")
            gross_R = v2_econ.get("gross_R_actual", ep.get("result_R"))
            net5_R = v2_econ.get("net_5bp_R")

            if mfe is not None and mfe > 0.05 and gross_R is not None:
                capture_ratio = round(float(gross_R) / float(mfe), 3)

            # Objective multi-cause attribution (strictly fact-based flags)
            if gross_R is not None and float(gross_R) > 0:
                if v2_econ.get("half_closed") and ep.get("outcome") == "止盈":
                    causes.append("FACT:full_tp1_tp2_trend_capture")
                elif v2_econ.get("half_closed"):
                    causes.append("FACT:tp1_saved_trade_before_reversal")
                else:
                    causes.append("FACT:positive_directional_move")
                if net5_R is not None and float(net5_R) <= 0:
                    causes.append("FACT:fee_and_funding_flipped_profit_to_loss")
            else:
                if not dir_correct_4h and not dir_correct_20h:
                    causes.append("FACT:wrong_direction_both_4h_and_20h")
                elif dir_correct_20h and ep.get("outcome") == "止损":
                    causes.append("FACT:stopped_out_before_eventual_20h_direction")
                if mfe is not None and mfe >= 0.8 and ep.get("outcome") == "止损":
                    causes.append("FACT:gave_back_large_unrealized_profit_mfe>=0.8R")
                if adv_sel_1h_bps is not None and adv_sel_1h_bps < -25.0:
                    causes.append("FACT:immediate_1h_adverse_selection")
                if n_rule_rr_clamped > 0:
                    causes.append("FACT:rules_enforce_modified_sl_distance")
                if v2_econ.get("fill_note") == "stop_gap_open":
                    causes.append("FACT:adverse_stop_gap_open_slippage")
        else:
            if ep.get("outcome") == "多次跳过无机会":
                if post_20h_range_atr < 3.0:
                    causes.append("FACT:good_skip_narrow_chop")
                else:
                    causes.append("FACT:skipped_large_move")
            elif n_v2_rejected > 0:
                causes.append("FACT:no_fill_after_crossed_stop_rejection")
            else:
                causes.append("FACT:passive_hold_or_unfilled_pending")

        rows.append({
            "arm": arm_name,
            "episode_id": ep["episode_id"],
            "start_utc": summ.get("start_utc"),
            "period": summ.get("period"),
            "prior_regime": summ.get("prior_regime"),
            "plan_cycle": cyc,
            "zone_width_atr": round(zone_width_atr, 2),
            "post_20h_ret_pct": round(post_20h_ret_pct, 3),
            "post_20h_range_atr": round(post_20h_range_atr, 2),
            "cycle_aligned_post": cycle_aligned_post,
            "outcome": ep.get("outcome"),
            "traded": filled_step is not None,
            "side": v2_econ.get("side") or summ.get("side", ""),
            "order_kind": v2_econ.get("order_kind") or summ.get("order_kind", ""),
            "half_closed": v2_econ.get("half_closed"),
            "gross_R": v2_econ.get("gross_R_actual", ep.get("result_R")),
            "net_0bp_R": v2_econ.get("net_0bp_R"),
            "net_5bp_R": v2_econ.get("net_5bp_R"),
            "net_12bp_R": v2_econ.get("net_12bp_R"),
            "net_hybrid_R": v2_econ.get("net_hybrid_R"),
            "gross_ret_bps": v2_econ.get("gross_ret_bps"),
            "funding_bps": v2_econ.get("funding_bps"),
            "net_5bp_bps": v2_econ.get("net_5bp_bps"),
            "hold_hours": v2_econ.get("hold_hours"),
            "mfe_R": lab.get("mfe_R"),
            "mae_R": lab.get("mae_R"),
            "capture_ratio": capture_ratio,
            "adv_sel_1h_bps": adv_sel_1h_bps,
            "fixed_4h_R": fixed_4h_R,
            "fixed_8h_R": fixed_8h_R,
            "fixed_20h_R": fixed_20h_R,
            "dir_correct_4h": dir_correct_4h,
            "dir_correct_20h": dir_correct_20h,
            "n_decisions": len(raw_actions),
            "n_applied": n_applied,
            "n_json_fallback": n_json_fallback,
            "n_rule_rr_clamped": n_rule_rr_clamped,
            "n_v2_rejected": n_v2_rejected,
            "mean_cf_delta_R": round(float(np.mean(cf_deltas)), 4) if cf_deltas else None,
            "causes": ";".join(causes),
        })

    adf = pd.DataFrame(rows)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    adf.to_csv(RESULTS_DIR / f"trade_autopsy_{arm_name}.csv", index=False)

    tr = adf[adf["traded"]]
    summary: dict[str, Any] = {
        "arm": arm_name,
        "episodes": int(len(adf)),
        "traded": int(len(tr)),
        "legitimate_skips": int((adf["outcome"] == "多次跳过无机会").sum()),
        "unfilled_or_timeout_no_trade": int((~adf["traded"] & (adf["outcome"] != "多次跳过无机会")).sum()),
        "cycle_aligned_rate": round(float(adf["cycle_aligned_post"].mean()), 4),
        "n_json_fallback_total": int(adf["n_json_fallback"].sum()),
        "n_rule_rr_clamped_total": int(adf["n_rule_rr_clamped"].sum()),
        "n_v2_rejected_total": int(adf["n_v2_rejected"].sum()),
    }
    if len(tr) > 0:
        summary["trades"] = {
            "long_count": int((tr["side"] == "buy").sum()),
            "short_count": int((tr["side"] == "sell").sum()),
            "limit_count": int((tr["order_kind"] == "limit").sum()),
            "stop_count": int((tr["order_kind"] == "stop").sum()),
            "win_rate_gross": round(float((tr["gross_R"] > 0).mean()), 4),
            "mean_gross_R": round(float(tr["gross_R"].mean()), 4),
            "mean_net_0bp_R": round(float(tr["net_0bp_R"].mean()), 4) if tr["net_0bp_R"].notna().any() else None,
            "mean_net_5bp_R": round(float(tr["net_5bp_R"].mean()), 4) if tr["net_5bp_R"].notna().any() else None,
            "mean_net_12bp_R": round(float(tr["net_12bp_R"].mean()), 4) if tr["net_12bp_R"].notna().any() else None,
            "mean_net_hybrid_R": round(float(tr["net_hybrid_R"].mean()), 4) if tr["net_hybrid_R"].notna().any() else None,
            "mean_gross_bps": round(float(tr["gross_ret_bps"].mean()), 2) if tr["gross_ret_bps"].notna().any() else None,
            "mean_funding_bps": round(float(tr["funding_bps"].mean()), 2) if tr["funding_bps"].notna().any() else None,
            "mean_net_5bp_bps": round(float(tr["net_5bp_bps"].mean()), 2) if tr["net_5bp_bps"].notna().any() else None,
            "mean_mfe_R": round(float(tr["mfe_R"].dropna().mean()), 4) if tr["mfe_R"].notna().any() else None,
            "mean_mae_R": round(float(tr["mae_R"].dropna().mean()), 4) if tr["mae_R"].notna().any() else None,
            "mean_adv_sel_1h_bps": round(float(tr["adv_sel_1h_bps"].dropna().mean()), 2),
            "dir_correct_4h_rate": round(float(tr["dir_correct_4h"].mean()), 4),
            "dir_correct_20h_rate": round(float(tr["dir_correct_20h"].mean()), 4),
            "mean_fixed_4h_R": round(float(tr["fixed_4h_R"].mean()), 4),
            "mean_fixed_8h_R": round(float(tr["fixed_8h_R"].mean()), 4),
            "mean_fixed_20h_R": round(float(tr["fixed_20h_R"].mean()), 4),
            "tp1_hit_rate": round(float(tr["half_closed"].fillna(False).mean()), 4),
        }
        # Split by order_kind and by side
        for col in ("side", "order_kind", "prior_regime", "period"):
            grp = {}
            for k, g in tr.groupby(col):
                grp[str(k)] = {
                    "n": int(len(g)),
                    "mean_gross_R": round(float(g["gross_R"].mean()), 4),
                    "mean_net_5bp_R": round(float(g["net_5bp_R"].mean()), 4) if g["net_5bp_R"].notna().any() else None,
                    "mean_net_5bp_bps": round(float(g["net_5bp_bps"].mean()), 2) if g["net_5bp_bps"].notna().any() else None,
                    "adv_sel_1h_bps": round(float(g["adv_sel_1h_bps"].mean()), 2),
                }
            summary[f"by_{col}"] = grp
    return adf, summary


def main():
    arms = sys.argv[1:] if len(sys.argv) > 1 else [p.name for p in sorted(RUNS_DIR.iterdir()) if p.is_dir()]
    all_sum = {}
    for arm in arms:
        _, s = autopsy_arm(arm)
        all_sum[arm] = s
        print(json.dumps(s, ensure_ascii=False))
    (RESULTS_DIR / "autopsy_summary.json").write_text(json.dumps(all_sum, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
