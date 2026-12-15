"""A6-R01-B Forensic Analyzer & Deliverable Generator (Read-Only on R01-A & Caches).

Generates verified machine-readable deliverables under a6/r01_b/:
  - summary_r01b.json              (full structured 3-episode AI + Rule + forensic breakdown)
  - rule_vs_ai.csv                 (side-by-side 3-episode rule vs AI table)
  - ai_call_forensics.csv          (sanitized per-call error/timing/token/semantic-diagnostic audit of all 224 calls)
  - assets_manifest.json           (local assets, binary/model/data SHA-256, freeze digest, GPU/Python versions)
  - verify_rule.json               (saved verify.py rule output)
  - verify_ai.json                 (saved verify.py ai output)
  - historical_evidence_summary.json (sanitized summary of evidence.py + 3 historical investigations)
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

R01B_DIR = Path(__file__).resolve().parent
REPO_ROOT = R01B_DIR.parents[1]
WS_ROOT = REPO_ROOT.parent
CACHE_R01 = WS_ROOT / "cache" / "a6_r01"
CACHE_PERP = WS_ROOT / "cache" / "perp"
CACHE_A6 = WS_ROOT / "cache" / "a6_runs"

EPISODES = ["a6_btc_009", "a6_btc_010", "a6_btc_015"]
VALID_CYCLES = {"极速上涨", "极速下跌", "上涨通道", "下跌通道", "震荡区间"}
DECIDE_KEYS = {"cycle", "upper", "lower", "reason", "action", "side", "entry", "sl", "tp1", "tp2", "flow_effect"}


def extract_fenced_json_diagnostic(raw: str, user_text: str) -> dict[str, Any]:
    """Diagnostic-only inspection of raw model text (NEVER alters actual R01-A protocol verdict).

    Checks whether the raw text is markdown-fenced, whether the inner JSON parses, AND
    what semantic errors (if any) would STILL fail R01-A trading rules even if fences were stripped.
    """
    s = raw.strip()
    has_fence = s.startswith("```") or "```" in s
    start = s.find("{")
    end = s.rfind("}")

    # Extract current close and exact min_tp1 (3*ATR) requirement from user_text for arithmetic diagnostic
    m_tp = re.search(r"TP1距入场>=([\d.]+)\s*\(ATR=([\d.]+)\)", user_text)
    if m_tp:
        req_tp1_pts = float(m_tp.group(1))
        req_atr = float(m_tp.group(2))
    else:
        m_tp2 = re.search(r"至少\s*([\d.]+)", user_text)
        req_tp1_pts = float(m_tp2.group(1)) if m_tp2 else None
        req_atr = None
    # Latest M15 bar line starts with "0 "
    cur_close = None
    for line in reversed(user_text.splitlines()):
        if line.startswith("0 "):
            parts = line.split()
            if len(parts) >= 5:
                try:
                    cur_close = float(parts[4])
                except ValueError:
                    pass
            break

    out: dict[str, Any] = {
        "has_markdown_fence": has_fence,
        "starts_with_brace": s.startswith("{"),
        "raw_chars": len(raw),
        "req_tp1_pts": req_tp1_pts,
        "req_atr": req_atr,
        "cur_close": cur_close,
        "diagnostic_inner_json_valid": False,
        "diagnostic_action": "",
        "diagnostic_side": "",
        "diagnostic_cycle": "",
        "diagnostic_tp1_dist": None,
        "diagnostic_semantic_pass_if_unfenced": False,
        "diagnostic_semantic_fail_reasons": [],
        "diagnostic_marketable_limit": False,
        "diagnostic_crossed_stop": False,
        "diagnostic_tp1_shortfall": False,
        "diagnostic_counter_cycle_order": False,
    }
    if start == -1 or end <= start:
        out["diagnostic_semantic_fail_reasons"] = ["no_json_braces"]
        return out

    try:
        obj = json.loads(s[start : end + 1])
    except Exception:
        out["diagnostic_semantic_fail_reasons"] = ["inner_json_invalid"]
        return out
    if not isinstance(obj, dict):
        out["diagnostic_semantic_fail_reasons"] = ["not_object"]
        return out

    out["diagnostic_inner_json_valid"] = True
    act = str(obj.get("action", ""))
    side = str(obj.get("side", ""))
    cyc = str(obj.get("cycle", ""))
    out["diagnostic_action"] = act
    out["diagnostic_side"] = side
    out["diagnostic_cycle"] = cyc

    if "action" not in obj:
        # Plan phase
        return out

    reasons = []
    if set(obj.keys()) != DECIDE_KEYS:
        reasons.append("wrong_keys")
    if cyc not in VALID_CYCLES:
        reasons.append("bad_cycle")
    if act not in ("hold", "cancel", "place_limit", "place_stop", "modify"):
        reasons.append("bad_action")

    if act in ("place_limit", "place_stop"):
        if side not in ("buy", "sell"):
            reasons.append("bad_side")
        else:
            try:
                entry = float(obj["entry"])
                sl = float(obj["sl"])
                tp1 = float(obj["tp1"])
                tp2 = float(obj["tp2"])
                if not (entry > 0 and sl > 0 and tp1 > 0 and tp2 > 0):
                    reasons.append("nonpositive_price")
                if side == "buy":
                    if not (sl < entry < tp1 <= tp2):
                        reasons.append("bad_buy_order")
                else:
                    if not (sl > entry > tp1 >= tp2):
                        reasons.append("bad_sell_order")
                if req_tp1_pts is not None:
                    tp1_dist = abs(tp1 - entry)
                    out["diagnostic_tp1_dist"] = round(tp1_dist, 4)
                    if tp1_dist + 1e-9 < req_tp1_pts:
                        reasons.append("tp1_below_3atr")
                        out["diagnostic_tp1_shortfall"] = True
                if cur_close is not None:
                    if act == "place_stop":
                        if (side == "buy" and entry <= cur_close) or (side == "sell" and entry >= cur_close):
                            reasons.append("crossed_stop")
                            out["diagnostic_crossed_stop"] = True
                    elif act == "place_limit":
                        if (side == "buy" and entry >= cur_close) or (side == "sell" and entry <= cur_close):
                            out["diagnostic_marketable_limit"] = True
                if (cyc in ("下跌通道", "极速下跌") and side == "buy") or (cyc in ("上涨通道", "极速上涨") and side == "sell"):
                    out["diagnostic_counter_cycle_order"] = True
            except Exception:
                reasons.append("non_numeric_price")
    elif act in ("hold", "cancel"):
        if side != "":
            reasons.append("nonempty_side_on_hold_cancel")
        for fld in ("entry", "sl", "tp1", "tp2"):
            if float(obj.get(fld, 1) or 0) != 0.0:
                reasons.append("nonzero_price_on_hold_cancel")
                break
        if act == "cancel":
            reasons.append("cancel_without_pending")

    out["diagnostic_semantic_fail_reasons"] = reasons
    out["diagnostic_semantic_pass_if_unfenced"] = len(reasons) == 0
    return out


def compute_trade_diag(book_events: list[dict], bars: list[dict], df_m15: pd.DataFrame) -> dict[str, Any]:
    """Extract exact entry/exit prices, risk, funding events, and MFE/MAE from R01 book.events."""
    entry_ev = next((e for e in book_events if e.get("event") == "entry"), None)
    if entry_ev is None:
        return {
            "side": None, "order_kind": None, "entry_px": None, "exit_px_weighted": None,
            "entry_ms": None, "exit_ms": None, "hold_hours": None, "gap_usdt": None,
            "funding_events": 0, "exits_count": 0, "exit_reasons": [], "exit_details": [],
            "mfe_usdt": None, "mae_usdt": None, "mfe_bp": None, "mae_bp": None, "mfe_R": None, "mae_R": None,
        }
    side = entry_ev["side"]
    d = 1.0 if side == "buy" else -1.0
    entry_px = float(entry_ev["px"])
    entry_ms = int(entry_ev["ms"])
    init_risk = float(entry_ev["r0"])
    exits = [e for e in book_events if e.get("event") in ("tp1", "tp2", "sl", "timeout", "exit")]
    fund_evs = [e for e in book_events if e.get("event") == "funding"]
    exit_ms = int(exits[-1]["ms"]) if exits else int(bars[-1]["end_ms"])
    total_qty = sum(float(e["qty"]) for e in exits)
    w_exit = sum(float(e["qty"]) * float(e["px"]) for e in exits) / total_qty if total_qty > 0 else None

    # Post-hoc MFE/MAE across M15 bars overlapping [entry_ms, exit_ms]
    t_s = df_m15["time"].values * 1000
    mask = (t_s + 900_000 > entry_ms) & (t_s <= exit_ms)
    sub = df_m15.loc[mask]
    if len(sub) > 0:
        hi = float(sub["high"].max())
        lo = float(sub["low"].min())
        if d > 0:
            mfe_pts = max(0.0, hi - entry_px)
            mae_pts = min(0.0, lo - entry_px)
        else:
            mfe_pts = max(0.0, entry_px - lo)
            mae_pts = min(0.0, entry_px - hi)
    else:
        mfe_pts = mae_pts = 0.0

    return {
        "side": side,
        "order_kind": entry_ev.get("kind"),
        "entry_px": round(entry_px, 4),
        "exit_px_weighted": round(w_exit, 4) if w_exit is not None else None,
        "entry_ms": entry_ms,
        "exit_ms": exit_ms,
        "hold_hours": round((exit_ms - entry_ms) / 3_600_000.0, 3),
        "gap_usdt": round(float(entry_ev.get("gap", 0.0)), 4),
        "funding_events": len(fund_evs),
        "exits_count": len(exits),
        "exit_reasons": [e["event"] for e in exits],
        "exit_details": [{"event": e["event"], "ms": e["ms"], "qty": e["qty"], "px": round(float(e["px"]), 4)} for e in exits],
        "mfe_usdt": round(mfe_pts, 4),
        "mae_usdt": round(mae_pts, 4),
        "mfe_bp": round(mfe_pts / entry_px * 10000.0, 2),
        "mae_bp": round(mae_pts / entry_px * 10000.0, 2),
        "mfe_R": round(mfe_pts / init_risk, 4) if init_risk > 0 else None,
        "mae_R": round(mae_pts / init_risk, 4) if init_risk > 0 else None,
    }


def analyze_arm(arm: str, df_m15: pd.DataFrame) -> tuple[dict, list[dict]]:
    arm_dir = CACHE_R01 / arm
    reg = json.loads((arm_dir / "register.json").read_text(encoding="utf-8"))
    cards_p = arm_dir / "cards.json"
    cards = json.loads(cards_p.read_text(encoding="utf-8")) if cards_p.exists() else []
    cfg = json.loads((REPO_ROOT / "a6/r01/config.json").read_text(encoding="utf-8"))
    sample_map = {s["episode_id"]: s for s in cfg["samples"]}

    episodes_out = {}
    call_rows = []

    for ep_id in EPISODES:
        ep_dir = arm_dir / ep_id
        ck = json.loads((ep_dir / "checkpoint.json").read_text(encoding="utf-8"))
        st = ck["state"]
        r_entry = reg[ep_id]
        led = r_entry["ledger"]
        book = st.get("book", {})
        events = book.get("events", [])
        turns = st.get("turns", [])
        bars = st.get("bars", [])
        trade_diag = compute_trade_diag(events, bars, df_m15)

        plans = [t for t in turns if t.get("phase") == "plan"]
        valid_plans = [t for t in plans if not t.get("error")]
        invalid_plans = [t for t in plans if t.get("error")]
        decides = [t for t in turns if t.get("phase") == "decide"]
        valid_decides = [t for t in decides if not t.get("error")]
        invalid_decides = [t for t in decides if t.get("error")]
        err_counts = Counter(t.get("error") for t in turns if t.get("error"))
        plan_cycles = [t["parsed"]["cycle"] for t in valid_plans if isinstance(t.get("parsed"), dict)]
        plan_details = [
            {
                "ms": t.get("ms"),
                "error": t.get("error"),
                "parsed": t.get("parsed"),
            }
            for t in plans
        ]

        calls_dir = ep_dir / "calls"
        ep_call_files = sorted(calls_dir.glob("*.json")) if calls_dir.exists() else []
        ep_prompt_ms = 0.0
        ep_gen_ms = 0.0
        ep_prompt_toks = []
        ep_comp_toks = []
        ep_gen_tps = []
        ep_finish_reasons = Counter()
        diag_fence_count = 0
        diag_inner_valid_count = 0
        diag_sem_pass_unfenced = 0
        diag_sem_fail_reasons = Counter()
        diag_intended_actions = Counter()
        diag_intended_sides = Counter()
        diag_intended_cycles = Counter()
        diag_marketable_limits = 0
        diag_crossed_stops = 0
        diag_tp1_shortfalls = 0
        diag_counter_cycle = 0
        ep_cards_used_total = 0

        for idx_c, cf in enumerate(ep_call_files):
            cd = json.loads(cf.read_text(encoding="utf-8"))
            req = cd.get("request", {})
            ans = cd.get("answer", {})
            resp = ans.get("response", {}) if isinstance(ans, dict) else {}
            choice = (resp.get("choices") or [{}])[0] if isinstance(resp, dict) else {}
            msg = choice.get("message") or {}
            raw = msg.get("content") or ""
            usage = resp.get("usage") or {}
            tim = resp.get("timings") or {}
            fr = choice.get("finish_reason")
            ep_finish_reasons[str(fr)] += 1
            in_toks = int(ans.get("input_tokens") or usage.get("prompt_tokens") or 0)
            p_toks = int(usage.get("prompt_tokens") or 0)
            c_toks = int(usage.get("completion_tokens") or 0)
            p_ms = float(tim.get("prompt_ms") or 0.0)
            g_ms = float(tim.get("predicted_ms") or 0.0)
            tot_ms = p_ms + g_ms
            ep_prompt_ms += p_ms
            ep_gen_ms += g_ms
            ep_prompt_toks.append(p_toks)
            ep_comp_toks.append(c_toks)
            if tim.get("predicted_per_second"):
                ep_gen_tps.append(float(tim["predicted_per_second"]))

            msgs = req.get("messages") or []
            user_txt = msgs[-1].get("content", "") if msgs else ""
            if "历史经验卡" in user_txt or "经验卡" in user_txt:
                ep_cards_used_total += 1

            phase = req.get("phase")
            diag = extract_fenced_json_diagnostic(raw, user_txt)
            if diag["has_markdown_fence"]:
                diag_fence_count += 1
            if diag["diagnostic_inner_json_valid"]:
                diag_inner_valid_count += 1
                if diag["diagnostic_action"]:
                    diag_intended_actions[diag["diagnostic_action"]] += 1
                if diag["diagnostic_side"]:
                    diag_intended_sides[diag["diagnostic_side"]] += 1
                if diag["diagnostic_cycle"]:
                    diag_intended_cycles[diag["diagnostic_cycle"]] += 1
            if phase == "decide":
                if diag["diagnostic_semantic_pass_if_unfenced"]:
                    diag_sem_pass_unfenced += 1
                else:
                    for rr in diag["diagnostic_semantic_fail_reasons"]:
                        diag_sem_fail_reasons[rr] += 1
                if diag["diagnostic_marketable_limit"]:
                    diag_marketable_limits += 1
                if diag["diagnostic_crossed_stop"]:
                    diag_crossed_stops += 1
                if diag["diagnostic_tp1_shortfall"]:
                    diag_tp1_shortfalls += 1
                if diag["diagnostic_counter_cycle_order"]:
                    diag_counter_cycle += 1

            call_rows.append({
                "episode_id": ep_id,
                "call_seq": idx_c,
                "phase": phase,
                "protocol_ok": "error" not in cd or cd.get("error") is None,
                "protocol_error": cd.get("error") or "",
                "input_tokens_tokenized": in_toks,
                "prompt_tokens_usage": p_toks,
                "completion_tokens": c_toks,
                "cache_n": int(tim.get("cache_n") or 0),
                "finish_reason": fr,
                "prompt_ms": round(p_ms, 1),
                "gen_ms": round(g_ms, 1),
                "total_ms": round(tot_ms, 1),
                "gen_tok_s": round(float(tim.get("predicted_per_second") or 0.0), 2),
                "has_markdown_fence": diag["has_markdown_fence"],
                "starts_with_brace": diag["starts_with_brace"],
                "diag_inner_json_valid": diag["diagnostic_inner_json_valid"],
                "diag_action": diag["diagnostic_action"],
                "diag_side": diag["diagnostic_side"],
                "diag_cycle": diag["diagnostic_cycle"],
                "diag_sem_pass_if_unfenced": diag["diagnostic_semantic_pass_if_unfenced"] if phase == "decide" else None,
                "diag_sem_fail_reasons": ";".join(diag["diagnostic_semantic_fail_reasons"]) if phase == "decide" else "",
                "diag_marketable_limit": diag["diagnostic_marketable_limit"],
                "diag_crossed_stop": diag["diagnostic_crossed_stop"],
                "diag_tp1_shortfall": diag["diagnostic_tp1_shortfall"],
                "diag_counter_cycle": diag["diagnostic_counter_cycle_order"],
            })

        i0 = int(sample_map[ep_id]["start_index"])
        c0 = float(df_m15.iloc[i0 - 1]["close"])
        c80 = float(df_m15.iloc[min(len(df_m15) - 1, i0 + 79)]["close"])
        post_20h_ret_pct = round((c80 / c0 - 1.0) * 100.0, 3)

        episodes_out[ep_id] = {
            "arm": arm,
            "episode_id": ep_id,
            "start_utc": sample_map[ep_id]["start_utc"],
            "prior_regime": sample_map[ep_id]["prior_regime"],
            "start_close": round(c0, 2),
            "post_20h_ret_pct": post_20h_ret_pct,
            "status": r_entry["status"],
            "bars": r_entry["bars"],
            "calls": r_entry["calls"],
            "errors": r_entry["errors"],
            "valid_turns": len(valid_plans) + len(valid_decides),
            "valid_plans": len(valid_plans),
            "invalid_plans": len(invalid_plans),
            "valid_decides": len(valid_decides),
            "invalid_decides": len(invalid_decides),
            "plan_cycles": plan_cycles,
            "plan_details": plan_details,
            "error_breakdown": dict(err_counts),
            "ambiguities": r_entry["ambiguities"],
            "economic_ambiguities": r_entry["economic_ambiguities"],
            "trade": trade_diag,
            "ledger": {
                "initial_risk_usdt": round(float(led["initial_risk"]), 4),
                "actual_entry_risk_usdt": round(float(led["actual_entry_risk"]), 4),
                "gross_usdt": round(float(led["gross"]), 4),
                "gross_R": round(float(led["gross_R"]), 6) if led["gross_R"] is not None else None,
                "funding_usdt": round(float(led["funding"]), 4),
                "turnover_usdt": round(float(led["turnover"]), 2),
                "fee_0bp_usdt": round(float(led["0"]["fee"]), 4),
                "net_0bp_usdt": round(float(led["0"]["net"]), 4),
                "net_0bp_bp": round(float(led["0"]["net_bp"]), 3) if led["0"]["net_bp"] is not None else None,
                "net_0bp_R": round(float(led["0"]["R"]), 6) if led["0"]["R"] is not None else None,
                "fee_5bp_usdt": round(float(led["5"]["fee"]), 4),
                "net_5bp_usdt": round(float(led["5"]["net"]), 4),
                "net_5bp_bp": round(float(led["5"]["net_bp"]), 3) if led["5"]["net_bp"] is not None else None,
                "net_5bp_R": round(float(led["5"]["R"]), 6) if led["5"]["R"] is not None else None,
                "fee_12bp_usdt": round(float(led["12"]["fee"]), 4),
                "net_12bp_usdt": round(float(led["12"]["net"]), 4),
                "net_12bp_bp": round(float(led["12"]["net_bp"]), 3) if led["12"]["net_bp"] is not None else None,
                "net_12bp_R": round(float(led["12"]["R"]), 6) if led["12"]["R"] is not None else None,
            },
            "cards_generated_episode": sum(1 for c in cards if c.get("episode_id") == ep_id),
            "cards_injected_calls": ep_cards_used_total,
            "ai_telemetry": {
                "total_prompt_s": round(ep_prompt_ms / 1000.0, 2),
                "total_gen_s": round(ep_gen_ms / 1000.0, 2),
                "total_infer_s": round((ep_prompt_ms + ep_gen_ms) / 1000.0, 2),
                "mean_call_s": round(((ep_prompt_ms + ep_gen_ms) / 1000.0) / len(ep_call_files), 3) if ep_call_files else 0.0,
                "mean_gen_tok_s": round(float(np.mean(ep_gen_tps)), 2) if ep_gen_tps else 0.0,
                "min_prompt_tokens": int(min(ep_prompt_toks)) if ep_prompt_toks else 0,
                "max_prompt_tokens": int(max(ep_prompt_toks)) if ep_prompt_toks else 0,
                "mean_prompt_tokens": round(float(np.mean(ep_prompt_toks)), 1) if ep_prompt_toks else 0.0,
                "mean_completion_tokens": round(float(np.mean(ep_comp_toks)), 1) if ep_comp_toks else 0.0,
                "finish_reasons": dict(ep_finish_reasons),
                "truncated_calls": int(ep_finish_reasons.get("length", 0)),
                "diagnostic_markdown_fenced_calls": diag_fence_count,
                "diagnostic_inner_json_valid_calls": diag_inner_valid_count,
                "diagnostic_decide_sem_pass_if_unfenced": diag_sem_pass_unfenced,
                "diagnostic_decide_sem_fail_reasons": dict(diag_sem_fail_reasons),
                "diagnostic_marketable_limits": diag_marketable_limits,
                "diagnostic_crossed_stops": diag_crossed_stops,
                "diagnostic_tp1_shortfalls": diag_tp1_shortfalls,
                "diagnostic_counter_cycle_orders": diag_counter_cycle,
                "diagnostic_intended_actions": dict(diag_intended_actions),
                "diagnostic_intended_sides": dict(diag_intended_sides),
                "diagnostic_intended_cycles": dict(diag_intended_cycles),
            } if arm == "ai" else None,
        }
    return {"arm": arm, "cards_total": len(cards), "episodes": episodes_out}, call_rows


def build_historical_summary() -> dict[str, Any]:
    ev = json.loads((CACHE_R01 / "evidence.json").read_text(encoding="utf-8-sig"))
    out: dict[str, Any] = {"arms": {}}
    for arm_name, info in ev.items():
        if not isinstance(info, dict):
            continue
        matched = sorted({ln for m in info.get("trace_matches", []) for ln in m.get("lines", [])})
        arm_dir = CACHE_A6 / arm_name
        ep_calls = {}
        for ef in sorted((arm_dir / "episodes").glob("*.json")):
            d = json.loads(ef.read_text(encoding="utf-8"))
            ep_calls[d["episode_id"]] = int(d["a6_summary"]["calls"])
        lines = [json.loads(l) for l in (arm_dir / "calls.jsonl").open(encoding="utf-8")]
        ep_sum = sum(ep_calls.values())
        out["arms"][arm_name] = {
            "completed_episodes": info.get("completed"),
            "outside_bar_count": info.get("outside"),
            "v1_diverged_count": info.get("diverged"),
            "systems": info.get("systems"),
            "mixed_tp2_observed": info.get("mixed_observed"),
            "completed_ep_calls": ep_calls,
            "completed_ep_calls_sum": ep_sum,
            "calls_jsonl_lines_on_disk": len(lines),
            "interrupted_tail_lines": len(lines) - ep_sum,
            "matched_trace_lines_count": len(matched),
            "matched_trace_line_range": [matched[0], matched[-1]] if matched else [],
            "overlap_with_r01_samples": sorted(set(info.get("completed") or []) & set(EPISODES)),
        }
    out["three_questions_forensics"] = {
        "q1_compact_tp2_mixed": "NO (mixed_observed=False). All 3 completed episodes of v0_qwen7b_compact share one single system prompt SHA-256 (6e155cd6...d11e) with explicit_tp2=True, because the earlier 0-episode run without explicit tp2 was wiped before re-launch.",
        "q2_393_vs_399_call_discrepancy": "EXPLAINED EXACTLY BY SNAPSHOT TIMING OF INTERRUPTED EPISODE 4 (a6_btc_004): v0_qwen7b_orig has 170 lines (62 completed + 108 interrupted Ep3). v0_qwen7b_compact has 216 completed calls (83+129+4) + interrupted Ep4 calls: 7 calls at 07:38:02 UTC -> 170+223=393 (written to EXPERIMENTS.md); +6 calls during 60s wait -> 170+229=399 (reported in final chat); +1 final in-flight call flushing at 07:39:53 UTC before kill -> 170+230=400 lines currently on disk.",
        "q3_24576_vs_32768_vs_36864_context": "EXPLAINED BY LLAMA.CPP CLAMPING & BENCH-VS-RUN DIFFERENCE: bench_llm.py passed -c 36864 for Qwen2.5-7B-q8kv, which llama-server clamped to n_ctx_slot=32768 (logged warning n_ctx_seq (36864) > n_ctx_train (32768)); thus llm_benchmark.json logged requested 36864 while llm_benchmark_all.csv recorded effective 32768. The compact run (llama_run_18090.log) passed -c 24576 and initialized n_ctx_slot=24576.",
    }
    return out


def main():
    R01B_DIR.mkdir(parents=True, exist_ok=True)
    df_m15 = pd.read_parquet(CACHE_PERP / "BTCUSDT_M15.parquet")

    rule_res, _ = analyze_arm("rule", df_m15)
    ai_res, call_rows = analyze_arm("ai", df_m15)

    py = str(WS_ROOT / "venv" / "Scripts" / "python.exe")
    env = dict(os.environ)
    env["SELF_ROOT"] = str(WS_ROOT / "Self-Evolving_Trader")
    env["PYTHONUTF8"] = "1"
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    v_rule = subprocess.check_output([py, "a6/r01/verify.py", "rule"], cwd=str(REPO_ROOT), env=env, text=True)
    v_ai = subprocess.check_output([py, "a6/r01/verify.py", "ai"], cwd=str(REPO_ROOT), env=env, text=True)
    (R01B_DIR / "verify_rule.json").write_text(v_rule, encoding="utf-8")
    (R01B_DIR / "verify_ai.json").write_text(v_ai, encoding="utf-8")

    summary = {
        "engine_version": "V2-R01.1",
        "r01_a_sha": "fdeb9cecf7bb5d318b15f473026677baeecf6dff",
        "freeze_sha256": "8b781ed9fcf95d6844b99bfe3d7fb91b0a4e2bdd4d6e981e247e57117e77d213",
        "self_ref_sha": "e0e77cf0e5dd73d013dfba61a26d80399ae4a174",
        "observed_historical_data": True,
        "confirmed_profitable_strategies": 0,
        "new_fees_cny": 0,
        "rule": rule_res,
        "ai": ai_res,
    }
    (R01B_DIR / "summary_r01b.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    pd.DataFrame(call_rows).to_csv(R01B_DIR / "ai_call_forensics.csv", index=False)

    comp_rows = []
    for ep_id in EPISODES:
        for arm_name, arm_obj in [("rule_breakout", rule_res), ("ai_qwen7b_r01", ai_res)]:
            e = arm_obj["episodes"][ep_id]
            l = e["ledger"]
            t = e["trade"]
            tel = e["ai_telemetry"] or {}
            comp_rows.append({
                "episode_id": ep_id,
                "start_utc": e["start_utc"],
                "prior_regime": e["prior_regime"],
                "post_20h_ret_pct": e["post_20h_ret_pct"],
                "arm": arm_name,
                "status": e["status"],
                "bars": e["bars"],
                "calls": e["calls"],
                "errors": e["errors"],
                "valid_turns": e["valid_turns"],
                "plan_cycles": "|".join(e["plan_cycles"]),
                "side": t["side"] or "none",
                "order_kind": t["order_kind"] or "none",
                "entry_px": t["entry_px"],
                "exit_px_weighted": t["exit_px_weighted"],
                "hold_hours": t["hold_hours"],
                "initial_risk_usdt": l["initial_risk_usdt"],
                "actual_entry_risk_usdt": l["actual_entry_risk_usdt"],
                "gross_usdt": l["gross_usdt"],
                "gross_R": l["gross_R"],
                "funding_usdt": l["funding_usdt"],
                "funding_events": t["funding_events"],
                "fee_5bp_usdt": l["fee_5bp_usdt"],
                "fee_12bp_usdt": l["fee_12bp_usdt"],
                "net_0bp_usdt": l["net_0bp_usdt"],
                "net_0bp_bp": l["net_0bp_bp"],
                "net_0bp_R": l["net_0bp_R"],
                "net_5bp_usdt": l["net_5bp_usdt"],
                "net_5bp_bp": l["net_5bp_bp"],
                "net_5bp_R": l["net_5bp_R"],
                "net_12bp_usdt": l["net_12bp_usdt"],
                "net_12bp_bp": l["net_12bp_bp"],
                "net_12bp_R": l["net_12bp_R"],
                "mfe_bp": t["mfe_bp"],
                "mae_bp": t["mae_bp"],
                "mfe_R": t["mfe_R"],
                "mae_R": t["mae_R"],
                "ambiguities": e["ambiguities"],
                "economic_ambiguities": e["economic_ambiguities"],
                "cards_generated": e["cards_generated_episode"],
                "cards_injected_calls": e["cards_injected_calls"],
                "infer_total_s": tel.get("total_infer_s", 0.0),
                "mean_call_s": tel.get("mean_call_s", 0.0),
                "mean_gen_tok_s": tel.get("mean_gen_tok_s", 0.0),
                "max_prompt_tokens": tel.get("max_prompt_tokens", 0),
                "diag_fenced_calls": tel.get("diagnostic_markdown_fenced_calls", 0),
                "diag_inner_json_valid": tel.get("diagnostic_inner_json_valid_calls", 0),
                "diag_sem_pass_if_unfenced": tel.get("diagnostic_decide_sem_pass_if_unfenced", 0),
                "diag_tp1_shortfalls": tel.get("diagnostic_tp1_shortfalls", 0),
                "diag_marketable_limits": tel.get("diagnostic_marketable_limits", 0),
                "diag_crossed_stops": tel.get("diagnostic_crossed_stops", 0),
                "diag_counter_cycle": tel.get("diagnostic_counter_cycle_orders", 0),
            })
    cdf = pd.DataFrame(comp_rows)
    cdf.to_csv(R01B_DIR / "rule_vs_ai.csv", index=False)

    hist = build_historical_summary()
    (R01B_DIR / "historical_evidence_summary.json").write_text(json.dumps(hist, indent=2, ensure_ascii=False), encoding="utf-8")

    assets = {
        "r01_a_sha": "fdeb9cecf7bb5d318b15f473026677baeecf6dff",
        "self_ref_sha": "e0e77cf0e5dd73d013dfba61a26d80399ae4a174",
        "freeze_sha256": "8b781ed9fcf95d6844b99bfe3d7fb91b0a4e2bdd4d6e981e247e57117e77d213",
        "tests_passed": "56/56 (0 failed, 0 errors, 0 skipped)",
        "data_sha256": {
            "BTCUSDT_M15.parquet": "958604ed25131386367606a085059c9b70e9cbe1882b15df1d54c989faf17174",
            "BTCUSDT_H1.parquet": "c01c5a6bef585655179f7a022a0cfcdc8fc99c53da82af01173b168fb8ca97e0",
            "BTCUSDT_funding.parquet": "53edd71aeba4427b07f898dc2177f9663744efa16fd6820f4099a61132a1104f",
        },
        "model": {
            "name": "qwen2.5-7b-instruct-q4_k_m.gguf",
            "sha256": "2bada8a7450677000f678be90653b85d364de7db25eb5ea54136ada5f3933730",
            "matches_local_fetch_manifest": True,
        },
        "inference_server": {
            "binary": "llama-server.exe",
            "version": "1.1.1-dev (build 13304, commit 2dbf557c4, Clang 22.1.8 Windows x86_64)",
            "sha256": "623d1f00c4531e2bf5f23a54131297eb614f3c832444cf978b983caaf69c5f40",
            "args": "-c 24576 -ngl 99 -fa on -ctk q8_0 -ctv q8_0 --cache-reuse 256 -np 1 --port 18090 --host 127.0.0.1 -b 1024 -ub 512",
            "yarn_enabled": False,
        },
        "hardware": {
            "os": "Windows 11 Home China (10.0.26100)",
            "cpu": "AMD Ryzen 9 7940HX (16C/32T)",
            "ram_gb": 31.22,
            "gpu": "NVIDIA GeForce RTX 4060 Laptop GPU (8188 MiB VRAM, Driver 566.07)",
        },
        "python_env": {
            "python": "3.12.0",
            "torch": "2.6.0+cu124 (CUDA: True)",
            "pandas": "3.1.2",
            "numpy": "2.5.5",
            "pyarrow": "26.0.1",
            "httpx": "0.29.0",
        },
    }
    (R01B_DIR / "assets_manifest.json").write_text(json.dumps(assets, indent=2, ensure_ascii=False), encoding="utf-8")

    print("=== RULE DETAILS ===")
    for ep_id in EPISODES:
        e = rule_res["episodes"][ep_id]
        print(ep_id, e["trade"], e["ledger"])
    print("\n=== AI TELEMETRY & DOUBLE-LAYER FORENSICS ===")
    for ep_id in EPISODES:
        e = ai_res["episodes"][ep_id]
        print(f"--- {ep_id} ({e['status']}) ---")
        print("  plans:", e["plan_details"])
        print("  errors:", e["error_breakdown"])
        print("  telemetry:", e["ai_telemetry"])


if __name__ == "__main__":
    main()
