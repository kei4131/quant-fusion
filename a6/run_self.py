"""Unified Resumable Runner for Self-Evolving_Trader Experiments (A6-1, A6-2 V2, A6-4).

Strict tagging:
  - Always tags as 'original_mechanism_plus_substitute_model' (never claims author historical replication).
  - Separates prompt modes cleanly: 'original', 'card_capped', 'compact_prompt'.
  - Persists every prompt, raw LLM response, inference params, orders, fills, labels, cards, counterfactuals.
  - Supports deterministic resume (skips already completed episodes).
  - Never modifies external Self-Evolving_Trader repository.
"""
from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import os
import random
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import pandas as pd

A6_DIR = Path(__file__).resolve().parent
REPO_ROOT = A6_DIR.parent
WS_ROOT = REPO_ROOT.parent
SELF_ROOT = WS_ROOT / "Self-Evolving_Trader"
CACHE_DIR = WS_ROOT / "cache" / "perp"
RUNS_DIR = WS_ROOT / "cache" / "a6_runs"
MODELS_DIR = WS_ROOT / "models"
LLAMA_SERVER = WS_ROOT / "tools" / "llama" / "llama-server.exe"
RESULTS_DIR = A6_DIR / "results"

for p in [str(SELF_ROOT), str(A6_DIR)]:
    if p not in sys.path:
        sys.path.insert(0, p)

from patches.self_engine_v2 import EpisodeRunnerV2, compute_trade_economics, run_episode_v2


def load_perp_data(symbol: str = "BTCUSDT") -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    from sim import config as C, data as D

    C.M15_PATH = CACHE_DIR / f"{symbol}_M15.parquet"
    C.H1_PATH = CACHE_DIR / f"{symbol}_H1.parquet"
    C.USE_TICK_FOR_SAME_BAR = False
    D._m15_cache = None
    D._h1_cache = None
    df = D.load_m15()
    fdf = pd.read_parquet(CACHE_DIR / f"{symbol}_funding.parquet").sort_values("time")
    return df, fdf["time"].astype(np.int64).values, fdf["last_funding_rate"].astype(np.float64).values


def start_llama_server(model_path: Path, ctx_size: int, port: int, kv_type: str = "q8_0", no_think: bool = False) -> subprocess.Popen:
    cmd = [
        str(LLAMA_SERVER),
        "-m", str(model_path),
        "-c", str(ctx_size),
        "-ngl", "99",
        "-fa", "on",
        "-ctk", kv_type,
        "-ctv", kv_type,
        "--cache-reuse", "256",
        "-np", "1",
        "--port", str(port),
        "--host", "127.0.0.1",
        "-b", "1024",
        "-ub", "512",
    ]
    if no_think:
        cmd.extend(["--reasoning-budget", "0"])
    if ctx_size > 32768 and "qwen2.5-7b" in model_path.name.lower():
        cmd.extend(["--rope-scaling", "yarn", "--rope-scale", "2", "--yarn-orig-ctx", "32768"])
    log_path = WS_ROOT / "cache" / f"llama_run_{port}.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    fh = log_path.open("w", encoding="utf-8")
    proc = subprocess.Popen(cmd, stdout=fh, stderr=subprocess.STDOUT)
    t0 = time.time()
    while time.time() - t0 < 120:
        if proc.poll() is not None:
            fh.close()
            raise RuntimeError(
                f"llama-server exited early ({proc.returncode}):\n"
                + log_path.read_text(encoding="utf-8", errors="ignore")[-800:]
            )
        try:
            r = httpx.get(f"http://127.0.0.1:{port}/health", timeout=2.0)
            if r.status_code == 200 and r.json().get("status") == "ok":
                return proc
        except Exception:
            pass
        time.sleep(0.5)
    proc.terminate()
    raise RuntimeError("llama-server startup timed out")


def build_compact_plan_prompt(warmup: pd.DataFrame, min_gap: float, atr: float, extra: str = "") -> tuple[str, str]:
    """Structured compact summary prompt (<3.5K tokens) for A6-4 prompt ablation ONLY."""
    from sim import config as C, data as D
    sys_txt = (
        "你是加密货币价格行为交易分析师。根据压缩后的 H1/M15 结构摘要与最近 24 根 M15 K 线，"
        "判断市场周期（极速上涨/极速下跌/上涨通道/下跌通道/震荡区间）并给出上方阻力(upper)与下方支撑(lower)。"
        f"硬性要求：upper - lower >= {min_gap:.2f}（{C.MIN_TP1_ATR:g} ATR，当前 ATR≈{atr:.2f}）；"
        "若无清晰结构（铁丝网），给 skip（5到50）跳过。只输出单个 JSON：\n"
        '{"cycle":"五选一","upper":数字,"lower":数字,"skip":0或整数,"reason":"简短理由"}'
    )
    m15_close = int(warmup["time"].iloc[-1]) + C.BASE_TF_SEC
    h1 = D.h1_closed_before(m15_close, 40)
    h1_hi, h1_lo = float(h1["high"].max()), float(h1["low"].min())
    h1_ret = (float(h1["close"].iloc[-1]) / float(h1["close"].iloc[0]) - 1.0) * 100.0
    h1_above = int((h1["close"] > h1["ema20"]).sum())
    w24 = warmup.tail(24)
    lines = ["序号 开 高 低 收 ema20 量"]
    for k, (_, r) in enumerate(w24.iterrows()):
        idx = k - len(w24) + 1
        lines.append(f"{idx} {r['open']:.2f} {r['high']:.2f} {r['low']:.2f} {r['close']:.2f} {r['ema20']:.2f} {r['tick_volume']:.0f}")
    usr_txt = (
        f"【硬性要求】阻力-支撑 >= {min_gap:.2f} (ATR={atr:.2f})\n"
        f"【H1近40根摘要】高={h1_hi:.2f} 低={h1_lo:.2f} 涨跌={h1_ret:+.2f}% 收于EMA20上={h1_above}/{len(h1)} "
        f"最新H1收={float(h1['close'].iloc[-1]):.2f} EMA20={float(h1['ema20'].iloc[-1]):.2f}\n"
        + (f"【辅助市场数据】\n{extra}\n" if extra else "")
        + "【最近24根M15(0=最新)】\n" + "\n".join(lines)
    )
    return sys_txt, usr_txt


def build_compact_decide_prompt(
    ctx: pd.DataFrame, state_text: str, cycle: str, cards_text: str,
    min_tp1_pts: float, atr: float, extra: str = ""
) -> tuple[str, str]:
    """Structured compact decide prompt (<3.5K tokens) for A6-4 prompt ablation ONLY."""
    from sim import config as C, data as D
    sys_txt = (
        "你是价格行为交易分析师，逐根 M15 做决策。动作五选一：hold / place_stop / place_limit / cancel / modify。\n"
        "规则：place_stop 买单 entry 必须高于当前收盘价，卖单 entry 必须低于当前收盘价；"
        "下单(place_stop/place_limit)必须同时给出四个正数价位 entry、sl、tp1、tp2（tp2 绝不能填 0，至少等于 tp1）；"
        "买单 tp1>entry 且 sl<entry 且 tp2>=tp1，卖单 tp1<entry 且 sl>entry 且 tp2<=tp1；tp1 距 entry 至少 "
        f"{C.MIN_TP1_ATR:g} ATR；不能主动平仓，持仓后止损锁定只能延伸 TP1/TP2。\n"
        "只输出单个 JSON：\n"
        '{"action":"五选一","side":"buy或sell","entry":数字,"sl":数字,"tp1":数字,"tp2":数字,"upper":阻力,"lower":支撑,"cycle":"五选一","reason":"简短理由"}'
    )
    m15_close = int(ctx["time"].iloc[-1]) + C.BASE_TF_SEC
    h1 = D.h1_closed_before(m15_close, 24)
    h1_hi, h1_lo = float(h1["high"].max()), float(h1["low"].min())
    h1_ret = (float(h1["close"].iloc[-1]) / float(h1["close"].iloc[0]) - 1.0) * 100.0
    w24 = ctx.tail(24)
    lines = ["序号 开 高 低 收 ema20 量"]
    for k, (_, r) in enumerate(w24.iterrows()):
        idx = k - len(w24) + 1
        lines.append(f"{idx} {r['open']:.2f} {r['high']:.2f} {r['low']:.2f} {r['close']:.2f} {r['ema20']:.2f} {r['tick_volume']:.0f}")
    parts = [
        f"【要求】TP1距入场>={min_tp1_pts:.2f} (ATR={atr:.2f}) | 上一根周期={cycle}",
        f"【H1近24根】高={h1_hi:.2f} 低={h1_lo:.2f} 涨跌={h1_ret:+.2f}% 收={float(h1['close'].iloc[-1]):.2f} EMA20={float(h1['ema20'].iloc[-1]):.2f}",
        f"【当前状态】{state_text}",
    ]
    if cards_text:
        parts.append("【历史案例（动作反事实净差评估，仅供参考，非规则）】\n" + cards_text[:12000])
    if extra:
        parts.append("【辅助市场数据】\n" + extra)
    parts.append("【最近24根M15(0=最新)】\n" + "\n".join(lines))
    return sys_txt, "\n\n".join(parts)


class ValidRuleDecider:
    """Clean transparent rule baseline (never crosses stop at submission, uses valid structural entries).

    Modes:
      - 'breakout': places valid buy/sell stop 0.25*ATR beyond recent 10-bar high/low aligned with H1 EMA20 trend.
      - 'limit_pullback': places passive buy/sell limit at M15 EMA20 when price pulls toward zone aligned with H1 EMA20.
    """

    def __init__(self, mode: str = "breakout"):
        self.mode = mode
        self.usage = {"prompt": 0, "completion": 0, "calls": 0}
        self.last_trace = None

    def plan(self, warmup: pd.DataFrame):
        from sim import config as C
        from sim.engine import ZonePlan
        atr = float(warmup["atr"].iloc[-1])
        hi = float(warmup["high"].tail(40).max())
        lo = float(warmup["low"].tail(40).min())
        if hi - lo < C.MIN_TP1_ATR * atr:
            mid = 0.5 * (hi + lo)
            half = 0.55 * C.MIN_TP1_ATR * atr
            hi, lo = mid + half, mid - half
        c_now = float(warmup["close"].iloc[-1])
        e_now = float(warmup["ema20"].iloc[-1])
        cyc = "上涨通道" if c_now > e_now else "下跌通道"
        return ZonePlan(cycle=cyc, upper=hi, lower=lo, reason=f"rule_{self.mode}", skip=0)

    def decide(self, ctx: pd.DataFrame, state):
        from sim import config as C, data as D
        from sim.engine import BarDecision
        if state.position is not None or state.pending is not None:
            return BarDecision("hold", reason="rule_hold_active")
        bar = ctx.iloc[-1]
        close = float(bar["close"])
        atr = float(bar["atr"])
        ema20 = float(bar["ema20"])
        m15_close = int(bar["time"]) + C.BASE_TF_SEC
        h1 = D.h1_closed_before(m15_close, 20)
        h1_bull = float(h1["close"].iloc[-1]) > float(h1["ema20"].iloc[-1]) if len(h1) else (close > ema20)
        hi = float(ctx["high"].tail(20).max())
        lo = float(ctx["low"].tail(20).min())
        tp1_d = max(C.MIN_TP1_ATR * atr * 1.05, 3.1 * atr)
        sl_d = tp1_d / 1.25  # RR = 1.25 inside [1.0, 1.5]
        tp2_d = tp1_d * 1.8

        if self.mode == "breakout":
            if h1_bull:
                entry = max(float(bar["high"]) + 0.1 * atr, close + 0.25 * atr)
                return BarDecision(
                    "place_stop", side="buy", entry=entry, sl=entry - sl_d,
                    tp1=entry + tp1_d, tp2=entry + tp2_d, upper=hi, lower=lo,
                    cycle="上涨通道", reason="rule_breakout_long",
                )
            entry = min(float(bar["low"]) - 0.1 * atr, close - 0.25 * atr)
            return BarDecision(
                "place_stop", side="sell", entry=entry, sl=entry + sl_d,
                tp1=entry - tp1_d, tp2=entry - tp2_d, upper=hi, lower=lo,
                cycle="下跌通道", reason="rule_breakout_short",
            )
        else:  # limit_pullback
            if h1_bull:
                entry = min(ema20, close - 0.35 * atr)
                return BarDecision(
                    "place_limit", side="buy", entry=entry, sl=entry - sl_d,
                    tp1=entry + tp1_d, tp2=entry + tp2_d, upper=hi, lower=lo,
                    cycle="上涨通道", reason="rule_limit_long",
                )
            entry = max(ema20, close + 0.35 * atr)
            return BarDecision(
                "place_limit", side="sell", entry=entry, sl=entry + sl_d,
                tp1=entry - tp1_d, tp2=entry - tp2_d, upper=hi, lower=lo,
                cycle="下跌通道", reason="rule_limit_short",
            )


def configure_cards_storage(arm_dir: Path, cards_per_side: int):
    from sim import config as C
    C.CARDS_DIR = arm_dir / "cards"
    C.COMPRESSED_OUT_DIR = C.CARDS_DIR / "compressed_out"
    C.COMPRESS_LOG = C.CARDS_DIR / "_compress_log.jsonl"
    C.EPISODES_DIR = arm_dir / "episodes"
    C.EPISODES_CSV = arm_dir / "episodes.csv"
    C.CARDS_PER_SIDE = cards_per_side
    C.OVERLAP_EXCLUDE_DAYS = 0  # schedule already strictly non-overlapping & chronological
    C.CARDS_DIR.mkdir(parents=True, exist_ok=True)
    C.EPISODES_DIR.mkdir(parents=True, exist_ok=True)


def run_arm(args):
    from sim import config as C, cards as CARDS, labels as LAB, llm, prompt as P, store
    from sim.ai_decider import AIDecider
    from sim.dummy_decider import DummyDecider
    from sim.engine import run_episode

    sched_all = json.loads((RESULTS_DIR / "episode_schedule.json").read_text(encoding="utf-8"))
    eps = sched_all[args.symbol]
    if args.subset == "smoke3":
        eps = [e for e in eps if e.get("in_smoke_3")]
    elif args.subset == "balanced10":
        eps = [e for e in eps if e.get("in_balanced_10")]
    elif args.limit > 0:
        eps = eps[: args.limit]

    arm_dir = RUNS_DIR / args.arm
    arm_dir.mkdir(parents=True, exist_ok=True)
    configure_cards_storage(arm_dir, args.cards_per_side)

    # Microstructure DB setup
    for k in ("TRADER_SNAPSHOT_DB", "TRADER_REPLAY_SOURCE", "TRADER_REPLAY_SYMBOL"):
        os.environ.pop(k, None)
    if args.use_flow:
        os.environ["TRADER_SNAPSHOT_DB"] = str((CACHE_DIR / "market_perp.sqlite3").absolute())
        os.environ["TRADER_REPLAY_SOURCE"] = "binance"
        os.environ["TRADER_REPLAY_SYMBOL"] = args.symbol

    df, fund_times, fund_rates = load_perp_data(args.symbol)

    # Patch prompt module ONLY if compact_prompt mode selected
    orig_plan_fn = P.build_plan_prompt
    orig_decide_fn = P.build_decide_prompt
    if args.prompt_mode == "compact_prompt":
        P.build_plan_prompt = build_compact_plan_prompt
        P.build_decide_prompt = build_compact_decide_prompt

    proc = None
    calls_log_path = arm_dir / "calls.jsonl"
    meta_info = {
        "arm": args.arm,
        "experiment_tag": "original_mechanism_plus_substitute_model" if args.decider == "ai" else f"rule_baseline_{args.decider}",
        "engine": args.engine,
        "decider": args.decider,
        "symbol": args.symbol,
        "market": "binance_futures_um",
        "prompt_mode": args.prompt_mode,
        "cards_per_side": args.cards_per_side,
        "use_cards": args.use_cards,
        "use_flow": args.use_flow,
        "model_file": args.model_file if args.decider == "ai" else "none",
        "ctx_size": args.ctx if args.decider == "ai" else 0,
        "kv_cache": args.kv if args.decider == "ai" else "none",
        "temperature": args.temperature,
        "max_tokens": args.max_tokens,
        "no_think": args.no_think,
        "subset": args.subset,
        "n_scheduled": len(eps),
        "started_at": datetime.now(timezone.utc).isoformat(),
    }
    (arm_dir / "arm_config.json").write_text(json.dumps(meta_info, indent=2, ensure_ascii=False), encoding="utf-8")

    try:
        if args.decider == "ai":
            model_path = MODELS_DIR / args.model_file
            assert model_path.exists(), f"Model missing: {model_path}"
            if not args.reuse_server:
                proc = start_llama_server(model_path, args.ctx, args.port, kv_type=args.kv, no_think=args.no_think)
            llm.MODEL = f"local:{args.model_file}"

            call_counter = [0]
            if calls_log_path.exists():
                call_counter[0] = sum(1 for _ in calls_log_path.open("r", encoding="utf-8"))

            def local_chat(system: str, user: str, max_tokens=None, temperature: float = 0.3,
                           reasoning_effort: str = "low", *, diagnostics: dict | None = None,
                           candidate_parser=None):
                usr = (user + "\n/no_think") if args.no_think else user
                mt = max_tokens or args.max_tokens
                payload = {
                    "model": "local",
                    "messages": [
                        {"role": "system", "content": system},
                        {"role": "user", "content": usr},
                    ],
                    "temperature": temperature if temperature is not None else args.temperature,
                    "max_tokens": mt,
                    "seed": 4131 + call_counter[0],
                    "cache_prompt": True,
                }
                if args.no_think:
                    payload["chat_template_kwargs"] = {"enable_thinking": False}
                t0 = time.perf_counter()
                r = httpx.post(
                    f"http://127.0.0.1:{args.port}/v1/chat/completions",
                    json=payload,
                    timeout=300.0,
                )
                r.raise_for_status()
                d = r.json()
                dt = time.perf_counter() - t0
                ch = d["choices"][0]
                msg = ch["message"]
                raw = msg.get("content") or ""
                clean = raw.split("</think>", 1)[1].strip() if "</think>" in raw else raw
                usage = d.get("usage") or {}
                fr = ch.get("finish_reason")
                if diagnostics is not None:
                    diagnostics.update(
                        finish_reason=fr,
                        termination="response",
                        reasoning_chars=len(msg.get("reasoning_content") or ""),
                        content_chars=len(clean),
                    )
                call_counter[0] += 1
                rec = {
                    "call_id": call_counter[0],
                    "ts": datetime.now(timezone.utc).isoformat(),
                    "phase": "plan" if candidate_parser else "decide",
                    "prompt_sha256": hashlib.sha256((system + "\n---\n" + user).encode("utf-8")).hexdigest(),
                    "prompt_chars": len(system) + len(user),
                    "prompt_tokens": usage.get("prompt_tokens", 0),
                    "completion_tokens": usage.get("completion_tokens", 0),
                    "latency_s": round(dt, 3),
                    "finish_reason": fr,
                    "raw_response": clean,
                }
                with calls_log_path.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                return clean, usage

            llm.chat = local_chat

        summaries = []
        for idx_k, ep_spec in enumerate(eps):
            ep_id = ep_spec["episode_id"]
            ep_json_path = C.EPISODES_DIR / f"{ep_id}.json"
            if ep_json_path.exists():
                existing = json.loads(ep_json_path.read_text(encoding="utf-8"))
                summaries.append(existing["a6_summary"])
                print(f"[resume skip] {ep_id} ({idx_k+1}/{len(eps)}) outcome={existing.get('outcome')} R={existing.get('result_R')}", flush=True)
                continue

            i0 = int(ep_spec["start_index"])
            around_time = int(df["time"].iloc[i0])
            t_ep0 = time.perf_counter()

            if args.decider == "ai":
                # Native CARDS.make_provider() enforces end_time < around_time strictly (sim/cards.py L474)
                card_prov = CARDS.make_provider() if args.use_cards else None
                decider = AIDecider(
                    card_provider=card_prov,
                    around_time=around_time,
                    max_tokens_plan=args.max_tokens,
                    max_tokens_decide=args.max_tokens,
                    temperature=args.temperature,
                )
            elif args.decider == "dummy":
                decider = DummyDecider(random.Random(4131 + idx_k))
                decider.usage = {"prompt": 0, "completion": 0, "calls": 0}
            elif args.decider in ("rule_breakout", "rule_limit"):
                decider = ValidRuleDecider("breakout" if args.decider == "rule_breakout" else "limit_pullback")
            else:
                raise ValueError(f"Unknown decider: {args.decider}")

            v2_meta = None
            if args.engine == "v0":
                ep = run_episode(df, decider, ep_id, random.Random(4131 + idx_k), train_only=False, start_index=i0)
            elif args.engine == "v2":
                ep, v2_meta = run_episode_v2(
                    df, decider, ep_id, start_index=i0,
                    fund_times=fund_times, fund_rates=fund_rates,
                )
            else:
                raise ValueError(f"Unknown engine: {args.engine}")

            ep_dt = round(time.perf_counter() - t_ep0, 2)
            ep_dict = dataclasses.asdict(ep)
            ep_dict["meta"] = {
                "arm": args.arm,
                "engine": args.engine,
                "prompt_mode": args.prompt_mode,
                "model": llm.MODEL if args.decider == "ai" else args.decider,
                "prompt_tokens": decider.usage["prompt"],
                "completion_tokens": decider.usage["completion"],
                "calls": decider.usage["calls"],
                "elapsed_s": ep_dt,
                "schedule_spec": ep_spec,
            }
            if v2_meta is not None:
                ep_dict["v2_meta"] = v2_meta

            # Compute objective triple-barrier & MFE/MAE labels (original sim/labels.py)
            if ep.result_R is not None:
                lab = LAB.compute_labels(ep_dict, df)
                if lab:
                    ep_dict["labels"] = lab

            # Extract & persist cards ONLY if write_cards enabled (strict chronological progression)
            n_cards = 0
            if args.use_cards and args.write_cards:
                new_cards = CARDS.extract_cards_from_episode(ep_dict, df)
                if new_cards:
                    # Save directly without triggering compression LLM call unless threshold hit
                    CARDS.save_cards(new_cards)
                    n_cards = len(new_cards)

            # Build concise episode summary row
            filled_step = next((s for s in ep_dict["steps"] if (s.get("decision") or {}).get("action") == "filled"), None)
            exit_step = next((s for s in ep_dict["steps"] if (s.get("decision") or {}).get("action") == "auto_exit"), None)
            n_skips = sum(1 for s in ep_dict["steps"] if s.get("event") == "skip")
            n_rezones = sum(1 for s in ep_dict["steps"] if s.get("event") == "rezone")
            dec_actions = [s["decision"]["action"] for s in ep_dict["steps"] if "decision" in s and s["decision"]["action"] not in ("filled", "auto_exit")]
            econ = (v2_meta or {}).get("economics") or {}

            summary = {
                "arm": args.arm,
                "engine": args.engine,
                "prompt_mode": args.prompt_mode,
                "episode_id": ep_id,
                "symbol": args.symbol,
                "start_index": i0,
                "start_utc": ep_spec["start_utc"],
                "period": ep_spec["period"],
                "prior_regime": ep_spec["prior_regime"],
                "prior_7d_ret_pct": ep_spec["prior_7d_ret_pct"],
                "plan_cycle": ep.cycle,
                "outcome": ep.outcome,
                "traded": filled_step is not None,
                "legitimate_skip": ep.outcome == "多次跳过无机会",
                "n_skips": n_skips,
                "n_rezones": n_rezones,
                "n_decisions": len(dec_actions),
                "n_place_stop": dec_actions.count("place_stop"),
                "n_place_limit": dec_actions.count("place_limit"),
                "n_cancel": dec_actions.count("cancel"),
                "n_modify": dec_actions.count("modify"),
                "n_hold": dec_actions.count("hold"),
                "rejected_crossed_stops": (v2_meta or {}).get("rejected_crossed_stops", 0),
                "marketable_limits": (v2_meta or {}).get("marketable_limits", 0),
                "side": econ.get("side") or (filled_step["position"]["side"] if filled_step and filled_step.get("position") else ""),
                "order_kind": econ.get("order_kind") or "",
                "fill_note": (v2_meta or {}).get("fill_note") or "",
                "native_R": round(float(ep.result_R), 6) if ep.result_R is not None else None,
                "gross_R": econ.get("gross_R_actual", round(float(ep.gross_R), 6) if ep.gross_R is not None else None),
                "net_0bp_R": econ.get("net_0bp_R"),
                "net_5bp_R": econ.get("net_5bp_R"),
                "net_12bp_R": econ.get("net_12bp_R"),
                "net_hybrid_R": econ.get("net_hybrid_R"),
                "gross_ret_bps": econ.get("gross_ret_bps"),
                "funding_bps": econ.get("funding_bps"),
                "net_0bp_bps": econ.get("net_0bp_bps"),
                "net_5bp_bps": econ.get("net_5bp_bps"),
                "net_12bp_bps": econ.get("net_12bp_bps"),
                "net_hybrid_bps": econ.get("net_hybrid_bps"),
                "hold_hours": econ.get("hold_hours"),
                "half_closed": econ.get("half_closed"),
                "mfe_R": (ep_dict.get("labels") or {}).get("mfe_R"),
                "mae_R": (ep_dict.get("labels") or {}).get("mae_R"),
                "calls": decider.usage["calls"],
                "prompt_tokens": decider.usage["prompt"],
                "completion_tokens": decider.usage["completion"],
                "new_cards": n_cards,
                "elapsed_s": ep_dt,
            }
            ep_dict["a6_summary"] = summary
            ep_json_path.write_text(json.dumps(ep_dict, ensure_ascii=False, indent=2), encoding="utf-8")
            summaries.append(summary)
            print(
                f"[{args.arm}] {idx_k+1}/{len(eps)} {ep_id} ({ep_spec['start_utc'][:10]} {ep_spec['prior_regime']}) "
                f"cyc={ep.cycle} out={ep.outcome} traded={summary['traded']} R={summary['native_R']} "
                f"5bp_bps={summary['net_5bp_bps']} calls={summary['calls']} t={ep_dt}s cards={n_cards}",
                flush=True,
            )

        # Save summary CSV & JSON to both arm_dir and results/
        sdf = pd.DataFrame(summaries)
        sdf.to_csv(arm_dir / "summary.csv", index=False)
        RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        sdf.to_csv(RESULTS_DIR / f"self_{args.arm}.csv", index=False)
        print(f"\n=== Completed arm {args.arm}: {len(summaries)} episodes saved -> {RESULTS_DIR / f'self_{args.arm}.csv'} ===", flush=True)
    finally:
        P.build_plan_prompt = orig_plan_fn
        P.build_decide_prompt = orig_decide_fn
        if proc is not None:
            proc.terminate()
            try:
                proc.wait(timeout=10)
            except Exception:
                proc.kill()


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--arm", required=True)
    p.add_argument("--engine", choices=["v0", "v2"], default="v0")
    p.add_argument("--decider", choices=["ai", "dummy", "rule_breakout", "rule_limit"], default="ai")
    p.add_argument("--symbol", default="BTCUSDT")
    p.add_argument("--subset", choices=["smoke3", "balanced10", "all36"], default="balanced10")
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--prompt-mode", choices=["original", "card_capped", "compact_prompt"], default="card_capped")
    p.add_argument("--cards-per-side", type=int, default=4)
    p.add_argument("--use-cards", action="store_true")
    p.add_argument("--write-cards", action="store_true")
    p.add_argument("--use-flow", action="store_true")
    p.add_argument("--model-file", default="qwen2.5-7b-instruct-q4_k_m.gguf")
    p.add_argument("--ctx", type=int, default=40960)
    p.add_argument("--kv", default="q4_0")
    p.add_argument("--port", type=int, default=18090)
    p.add_argument("--temperature", type=float, default=0.3)
    p.add_argument("--max-tokens", type=int, default=512)
    p.add_argument("--no-think", action="store_true")
    p.add_argument("--reuse-server", action="store_true")
    return p.parse_args()


if __name__ == "__main__":
    run_arm(parse_args())
