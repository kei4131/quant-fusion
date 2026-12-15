"""Isolated V2 Patched Execution & Accounting Engine for Self-Evolving_Trader.

Does NOT modify the external Self-Evolving_Trader repository.
Reuses Self-Evolving_Trader's EpisodeRunner, EpisodeState, ZonePlan, BarDecision,
rules.enforce, cards, and prompts, while fixing verified execution/accounting flaws:

  1. Crossed stop-order rejection at submission (Binance Futures -2021 rule):
     - buy stop requires entry > submit_close
     - sell stop requires entry < submit_close
     (Also logs marketable limit orders where buy limit >= submit_close or sell limit <= submit_close.)
  2. Honest gap-open fill pricing:
     - Buy stop fills at max(order.entry, bar.open) when bar.open >= order.entry (no phantom instant profit)
     - Sell stop fills at min(order.entry, bar.open) when bar.open <= order.entry
     - Buy limit fills at min(order.entry, bar.open) when bar.open <= order.entry
     - Sell limit fills at max(order.entry, bar.open) when bar.open >= order.entry
  3. Honest gap-through stop-loss fills:
     - Long SL when bar.open <= sl fills at bar.open (worse than sl)
     - Short SL when bar.open >= sl fills at bar.open (worse than sl)
  4. True entry risk & notional/R accounting + exact Binance USD-M perpetual funding settlements:
     - Tracks entry_time, tp1_time, exit_time
     - Deducts/credits exact historical funding_rate for every settlement inside (entry_time, exit_time]
       with 1.0 weight before TP1 half-close and 0.5 weight after TP1 half-close.
  5. Stratified fee regimes:
     - 0 bp (gross diagnostic)
     - 5 bp per side (standard perp taker / low-slippage)
     - 12 bp per side (conservative taker + spread + slippage)
     - Hybrid maker/taker (2 bp limit entry & TP limit; 5 bp stop entry, SL, timeout)
"""
from __future__ import annotations

import math
from copy import deepcopy
from dataclasses import dataclass, field, asdict
from typing import Any

import numpy as np
import pandas as pd

from sim import config as C, rules
from sim.engine import (
    BarDecision,
    Episode,
    EpisodeRunner,
    EpisodeState,
    ExecutionCosts,
    Order,
    Position,
    ZonePlan,
    _entry_triggers_up,
    _fill_pending,
    _snap,
    _touches_zone,
    _rezone,
)


def compute_funding_pnl_frac(
    side: str,
    entry_time: int,
    exit_time: int,
    tp1_time: int | None,
    fund_times: np.ndarray,
    fund_rates: np.ndarray,
) -> tuple[float, int]:
    """Return (funding_pnl_as_notional_fraction, n_settlements).

    Convention: positive funding rate => longs pay (-rate), shorts receive (+rate).
    Settlements counted for entry_time < t_f <= exit_time.
    If TP1 half-closed at tp1_time, settlements with t_f > tp1_time use 0.5 weight.
    """
    if fund_times is None or len(fund_times) == 0 or exit_time <= entry_time:
        return 0.0, 0
    lo = int(np.searchsorted(fund_times, entry_time, side="right"))
    hi = int(np.searchsorted(fund_times, exit_time, side="right"))
    if hi <= lo:
        return 0.0, 0
    sign = -1.0 if side == "buy" else 1.0
    total = 0.0
    for idx in range(lo, hi):
        t_f = int(fund_times[idx])
        w = 0.5 if (tp1_time is not None and t_f > tp1_time) else 1.0
        total += sign * w * float(fund_rates[idx])
    return total, hi - lo


def compute_trade_economics(
    *,
    side: str,
    order_kind: str,
    planned_entry: float,
    actual_entry: float,
    sl: float,
    tp1: float,
    tp2: float,
    half_closed: bool,
    exit_px: float,
    outcome: str,
    entry_time: int,
    exit_time: int,
    tp1_time: int | None,
    fund_times: np.ndarray | None,
    fund_rates: np.ndarray | None,
) -> dict[str, Any]:
    """Compute honest gross, funding, and stratified fee economics (both notional % and R)."""
    direction = 1.0 if side == "buy" else -1.0
    planned_risk = abs(planned_entry - sl)
    actual_risk = abs(actual_entry - sl)
    risk_denom = actual_risk if actual_risk > 1e-12 else (planned_risk if planned_risk > 1e-12 else 1.0)

    if half_closed:
        gross_pts = 0.5 * direction * (tp1 - actual_entry) + 0.5 * direction * (exit_px - actual_entry)
        avg_exit = 0.5 * (tp1 + exit_px)
    else:
        gross_pts = direction * (exit_px - actual_entry)
        avg_exit = exit_px

    gross_notional_ret = gross_pts / actual_entry if actual_entry > 0 else 0.0
    gross_R_actual = gross_pts / risk_denom
    gross_R_planned = gross_pts / planned_risk if planned_risk > 1e-12 else 0.0

    fund_frac, n_fund = compute_funding_pnl_frac(
        side, entry_time, exit_time, tp1_time, fund_times, fund_rates
    )
    risk_frac = risk_denom / actual_entry if actual_entry > 0 else 1.0
    fund_R = fund_frac / risk_frac if risk_frac > 1e-12 else 0.0

    # Fee regimes (one-side bps applied to entry notional + exit notional)
    def net_under(entry_bps: float, tp_bps: float, final_exit_bps: float) -> tuple[float, float, float]:
        e_cost = (entry_bps / 10000.0)
        if half_closed:
            x_cost = 0.5 * (tp1 / actual_entry) * (tp_bps / 10000.0) + 0.5 * (exit_px / actual_entry) * (final_exit_bps / 10000.0)
        else:
            x_cost = (exit_px / actual_entry) * (final_exit_bps / 10000.0)
        fee_frac = e_cost + x_cost
        net_frac = gross_notional_ret + fund_frac - fee_frac
        net_R = net_frac / risk_frac if risk_frac > 1e-12 else 0.0
        return round(fee_frac * 10000, 4), round(net_frac * 10000, 4), round(net_R, 6)

    # 0 bp, 5 bp, 12 bp symmetric; hybrid maker(2bp)/taker(5bp)
    f0_bps, n0_bps, n0_R = net_under(0.0, 0.0, 0.0)
    f5_bps, n5_bps, n5_R = net_under(5.0, 5.0, 5.0)
    f12_bps, n12_bps, n12_R = net_under(12.0, 12.0, 12.0)

    entry_hyb = 2.0 if order_kind == "limit" else 5.0
    final_hyb = 2.0 if outcome == "止盈" else 5.0
    fh_bps, nh_bps, nh_R = net_under(entry_hyb, 2.0, final_hyb)

    return {
        "side": side,
        "order_kind": order_kind,
        "planned_entry": round(planned_entry, 4),
        "actual_entry": round(actual_entry, 4),
        "entry_slip_bps": round(direction * (actual_entry - planned_entry) / planned_entry * 10000, 4) if planned_entry > 0 else 0.0,
        "sl": round(sl, 4),
        "tp1": round(tp1, 4),
        "tp2": round(tp2, 4),
        "half_closed": bool(half_closed),
        "exit_px": round(exit_px, 4),
        "outcome": outcome,
        "entry_time": int(entry_time),
        "exit_time": int(exit_time),
        "tp1_time": int(tp1_time) if tp1_time is not None else None,
        "hold_hours": round((exit_time - entry_time) / 3600.0, 3),
        "planned_risk_bps": round((planned_risk / planned_entry) * 10000, 3) if planned_entry > 0 else 0.0,
        "actual_risk_bps": round(risk_frac * 10000, 3),
        "gross_ret_bps": round(gross_notional_ret * 10000, 4),
        "gross_R_actual": round(gross_R_actual, 6),
        "gross_R_planned": round(gross_R_planned, 6),
        "funding_bps": round(fund_frac * 10000, 4),
        "funding_R": round(fund_R, 6),
        "funding_events": int(n_fund),
        "net_0bp_bps": n0_bps,
        "net_0bp_R": n0_R,
        "net_5bp_bps": n5_bps,
        "net_5bp_R": n5_R,
        "fee_5bp_bps": f5_bps,
        "net_12bp_bps": n12_bps,
        "net_12bp_R": n12_R,
        "fee_12bp_bps": f12_bps,
        "net_hybrid_bps": nh_bps,
        "net_hybrid_R": nh_R,
        "fee_hybrid_bps": fh_bps,
    }


def fill_price_v2(order: Order, bar: dict | pd.Series) -> tuple[bool, float, str]:
    """Honest OHLC fill check & execution price.

    Returns (filled, fill_price, fill_note).
    """
    o, h, l = float(bar["open"]), float(bar["high"]), float(bar["low"])
    if order.kind == "stop":
        if order.side == "buy":
            if h >= order.entry:
                if o >= order.entry:
                    return True, o, "stop_gap_open"
                return True, order.entry, "stop_intraday"
            return False, 0.0, ""
        else:
            if l <= order.entry:
                if o <= order.entry:
                    return True, o, "stop_gap_open"
                return True, order.entry, "stop_intraday"
            return False, 0.0, ""
    else:  # limit
        if order.side == "buy":
            if l <= order.entry:
                if o <= order.entry:
                    return True, o, "limit_gap_open"
                return True, order.entry, "limit_intraday"
            return False, 0.0, ""
        else:
            if h >= order.entry:
                if o >= order.entry:
                    return True, o, "limit_gap_open"
                return True, order.entry, "limit_intraday"
            return False, 0.0, ""


def exit_hit_v2(pos: Position, bar: dict | pd.Series, bar_time: int, *, tp1_time_box: list) -> tuple[bool, float | None, str]:
    """Honest exit evaluation with gap-open stop-loss repricing and conservative same-bar SL priority."""
    o, h, l = float(bar["open"]), float(bar["high"]), float(bar["low"])
    buy = pos.side == "buy"

    def sl_fill_price(sl_px: float) -> float:
        if buy:
            return min(o, sl_px) if o <= sl_px else sl_px
        return max(o, sl_px) if o >= sl_px else sl_px

    def do_half():
        risk = pos.initial_risk or abs(pos.entry - pos.sl)
        rr1 = abs(pos.tp1 - pos.entry) / risk if risk > 0 else 0.0
        pos.realized_R += 0.5 * rr1
        pos.half_closed = True
        if not tp1_time_box:
            tp1_time_box.append(int(bar_time) + C.BASE_TF_SEC)

    if not pos.half_closed:
        # Gap-open SL first
        if (buy and o <= pos.sl) or (not buy and o >= pos.sl):
            return True, o, "止损"
        hit_sl = (l <= pos.sl) if buy else (h >= pos.sl)
        hit_tp1 = (h >= pos.tp1) if buy else (l <= pos.tp1)
        if hit_sl and hit_tp1:
            # Conservative OHLC ordering: SL first when both hit on same bar
            return True, sl_fill_price(pos.sl), "止损"
        if hit_sl:
            return True, sl_fill_price(pos.sl), "止损"
        if hit_tp1:
            do_half()
        else:
            return False, None, ""

    # Remaining half (or tp2 == tp1)
    if pos.tp2 == pos.tp1:
        return True, pos.tp2, "止盈"
    if (buy and o <= pos.sl) or (not buy and o >= pos.sl):
        return True, o, "止损"
    hit_sl = (l <= pos.sl) if buy else (h >= pos.sl)
    hit_tp2 = (h >= pos.tp2) if buy else (l <= pos.tp2)
    if hit_sl and hit_tp2:
        return True, sl_fill_price(pos.sl), "止损"
    if hit_tp2:
        return True, pos.tp2, "止盈"
    if hit_sl:
        return True, sl_fill_price(pos.sl), "止损"
    return False, None, ""


def entry_bar_exit_v2(pos: Position, order: Order, bar: dict | pd.Series, bar_time: int, *, tp1_time_box: list) -> tuple[bool, float | None, str]:
    """Conservative entry-bar exit check using only prices known not earlier than fill."""
    o, h, l, c = float(bar["open"]), float(bar["high"]), float(bar["low"]), float(bar["close"])
    up = _entry_triggers_up(order)
    at_open = (o >= order.entry) if up else (o <= order.entry)
    if at_open:
        # Already filled at open; check immediate SL/TP on full bar (conservative SL-first)
        return exit_hit_v2(pos, {"open": o, "high": h, "low": l, "close": c}, bar_time, tp1_time_box=tp1_time_box)
    # Filled intraday: worst-case conservative check on bar high/low after fill
    # For buy stop (up=True): price went up to entry, then could go to high or drop to close (or low after touch).
    # Original engine checks (hi then close) for up=True; to be strictly conservative without tick data,
    # if SL is touched on entry bar we assume SL could occur after entry unless open already cleared it.
    buy = pos.side == "buy"
    # Check if SL hit on entry bar at all -> conservative SL priority on OHLC proxy
    hit_sl_bar = (l <= pos.sl) if buy else (h >= pos.sl)
    hit_tp_bar = (h >= pos.tp1) if buy else (l <= pos.tp1)
    if hit_sl_bar:
        return True, pos.sl, "止损"
    if hit_tp_bar:
        return exit_hit_v2(pos, {"open": pos.entry, "high": h, "low": l, "close": c}, bar_time, tp1_time_box=tp1_time_box)
    return False, None, ""


class EpisodeRunnerV2(EpisodeRunner):
    """V2 patched EpisodeRunner with honest Binance Futures execution & funding accounting."""

    def __init__(
        self,
        decider,
        episode_id: str,
        *,
        costs: ExecutionCosts | None = None,
        fund_times: np.ndarray | None = None,
        fund_rates: np.ndarray | None = None,
        reject_marketable_limit: bool = False,
    ):
        super().__init__(decider, episode_id, use_ticks=False, costs=costs)
        self.fund_times = fund_times
        self.fund_rates = fund_rates
        self.reject_marketable_limit = reject_marketable_limit
        self.v2_meta: dict[str, Any] = {
            "rejected_crossed_stops": 0,
            "marketable_limits": 0,
            "fill_note": None,
            "planned_entry": None,
            "actual_entry": None,
            "order_kind": None,
            "entry_time": None,
            "exit_time": None,
            "tp1_time": None,
            "economics": None,
        }
        self._tp1_time_box: list[int] = []
        self._active_order_kind: str = ""
        self._planned_entry: float = 0.0
        self._entry_time: int = 0

    def _finish(self, outcome: str, *, exit_px: float | None = None):
        super()._finish(outcome, exit_px=exit_px)
        if exit_px is not None and self.state.position is not None and self._entry_time:
            last_t = int(self._bars[-1]["time"]) + C.BASE_TF_SEC if self._bars else self._entry_time
            p = self.state.position
            econ = compute_trade_economics(
                side=p.side,
                order_kind=self._active_order_kind or "unknown",
                planned_entry=self._planned_entry or p.entry,
                actual_entry=p.entry,
                sl=p.sl,
                tp1=p.tp1,
                tp2=p.tp2,
                half_closed=p.half_closed,
                exit_px=exit_px,
                outcome=outcome,
                entry_time=self._entry_time,
                exit_time=last_t,
                tp1_time=self._tp1_time_box[0] if self._tp1_time_box else None,
                fund_times=self.fund_times,
                fund_rates=self.fund_rates,
            )
            self.v2_meta["exit_time"] = last_t
            self.v2_meta["tp1_time"] = econ["tp1_time"]
            self.v2_meta["economics"] = econ
            # Update episode net_R to reflect V2 5bp + funding by default? Keep episode.result_R synced with costs + funding
            self.ep.gross_R = econ["gross_R_actual"]
            self.ep.result_R = self.ep.net_R = econ["net_5bp_R"]
            self.ep.cost_R = round(econ["gross_R_actual"] - econ["net_5bp_R"], 6)

    def _process(self, df, j, bar, bar_time, *, passive=False):
        st = self.state
        plan = self.plan
        if not self.engaged:
            if _touches_zone(bar, self.upper_band, self.lower_band):
                self.engaged = True
            else:
                mid = (plan.upper + plan.lower) / 2
                half_span = abs(plan.upper - plan.lower) / 2
                if (
                    abs(bar["close"] - mid) > (half_span + C.REZONE_LEAVE_ATR * self.atr)
                    and st.pending is None
                    and st.position is None
                ):
                    if self.rezone_count >= C.MAX_REZONE:
                        self._finish("多次换区间未触发")
                        return
                    self._do_rezone(df, j, bar_time)
                return

        if self.engaged and st.pending is None and st.position is None:
            mid = (plan.upper + plan.lower) / 2
            half_span = abs(plan.upper - plan.lower) / 2
            if abs(bar["close"] - mid) > (half_span + C.REZONE_LEAVE_ATR * self.atr):
                if self.rezone_count >= C.MAX_REZONE:
                    self._finish("多次换区间未成交")
                    return
                self._do_rezone(df, j, bar_time)
                self.engaged = False
                return

        # Existing position exit (V2 gap-aware)
        if st.position is not None:
            done, exit_px, outcome = exit_hit_v2(
                st.position, bar, bar_time, tp1_time_box=self._tp1_time_box
            )
            if done:
                self._finish_auto_exit(j, bar, exit_px, outcome)
                return

        # Pending order fill (V2 honest fill price & recomputed risk)
        if st.position is None and st.pending is not None:
            o = st.pending
            filled, fill_px, fill_note = fill_price_v2(o, bar)
            if filled:
                self._active_order_kind = o.kind
                self._planned_entry = o.entry
                self._entry_time = int(bar_time)
                self.v2_meta["order_kind"] = o.kind
                self.v2_meta["planned_entry"] = o.entry
                self.v2_meta["actual_entry"] = fill_px
                self.v2_meta["fill_note"] = fill_note
                self.v2_meta["entry_time"] = int(bar_time)

                # Recompute actual risk from actual fill_px
                buy = o.side == "buy"
                # Edge case: gap-open jumped past SL already
                if (buy and fill_px <= o.sl) or (not buy and fill_px >= o.sl):
                    actual_risk = abs(o.entry - o.sl)
                    st.risk = actual_risk
                    st.position = Position(o.side, fill_px, o.sl, o.tp1, o.tp2, initial_risk=actual_risk)
                    st.pending = None
                    self.ep.steps.append(
                        _snap(j, bar, st, BarDecision("filled"), extra={"filled_at": fill_px, "fill_note": fill_note + "_sl_breached"})
                    )
                    self._finish_auto_exit(j, bar, fill_px, "止损")
                    return

                actual_risk = abs(fill_px - o.sl)
                st.risk = actual_risk
                st.position = Position(o.side, fill_px, o.sl, o.tp1, o.tp2, initial_risk=actual_risk)
                st.pending = None
                fill = _snap(
                    j, bar, st, BarDecision("filled"),
                    extra={"filled_at": fill_px, "planned_entry": o.entry, "fill_note": fill_note},
                )
                self.ep.steps.append(fill)
                done, exit_px, outcome = entry_bar_exit_v2(
                    st.position, o, bar, bar_time, tp1_time_box=self._tp1_time_box
                )
                if done:
                    self._finish_auto_exit(j, bar, exit_px, outcome)
                elif st.position.half_closed:
                    fill["position"] = asdict(st.position)
                return

        if passive:
            self.ep.steps.append(
                _snap(j, bar, st, BarDecision("hold", reason="离线补算，仅执行原订单"), extra={"offline": True})
            )
            return
        ctx = df.iloc[max(0, j - C.CONTEXT_BARS + 1) : j + 1].reset_index(drop=True)
        dec = self.decider.decide(ctx, st)
        self.commit_decision_v2(df, j, dec)

    def commit_decision_v2(self, df, j, dec: BarDecision, *, manual: bool = False):
        if not self.active or self.done or self.skip_left:
            return False
        bar = df.iloc[j]
        if self.ep is None:
            self._make_ep(j, int(bar["time"]), float(bar["atr"]))
            self.ep.steps.append(self._zone_event(int(bar["time"])))
        if any(s.get("bar_index") == j and "decision" in s for s in reversed(self.ep.steps)):
            return False

        st = self.state
        before = deepcopy(st)
        submit_close = float(bar["close"])
        v2_reject_reason = ""

        a = dec.action
        if a in ("place_stop", "place_limit") and st.position is None:
            if a == "place_stop":
                if dec.side == "buy" and dec.entry <= submit_close:
                    v2_reject_reason = f"V2拒绝已越过触发价的买突破单(entry={dec.entry:.2f}<=close={submit_close:.2f})"
                    self.v2_meta["rejected_crossed_stops"] += 1
                elif dec.side == "sell" and dec.entry >= submit_close:
                    v2_reject_reason = f"V2拒绝已越过触发价的卖突破单(entry={dec.entry:.2f}>=close={submit_close:.2f})"
                    self.v2_meta["rejected_crossed_stops"] += 1
            elif a == "place_limit":
                if (dec.side == "buy" and dec.entry >= submit_close) or (dec.side == "sell" and dec.entry <= submit_close):
                    self.v2_meta["marketable_limits"] += 1
                    if self.reject_marketable_limit:
                        v2_reject_reason = f"V2拒绝已穿价限价单(entry={dec.entry:.2f},close={submit_close:.2f})"

            if not v2_reject_reason:
                try:
                    sl, tp1, tp2 = rules.enforce(dec.side, dec.entry, dec.sl, dec.tp1, dec.tp2)
                    dec.sl, dec.tp1, dec.tp2 = sl, tp1, tp2
                    kind = "stop" if a == "place_stop" else "limit"
                    st.pending = Order(kind, dec.side, dec.entry, sl, tp1, tp2)
                except rules.RuleError as exc:
                    v2_reject_reason = f"RuleError:{exc}"
        elif a == "cancel":
            st.pending = None
        elif a == "modify":
            # Delegate exact native modify logic
            from sim.engine import _apply_decision
            _apply_decision(dec, st)

        if v2_reject_reason:
            dec.reason = f"[{v2_reject_reason}] " + dec.reason

        self._update_zone(dec, bar)
        trace = getattr(self.decider, "last_trace", None)
        self.ep.steps.append(
            _snap(
                j, bar, st, dec,
                extra={
                    "zone": {
                        "upper": self.plan.upper,
                        "lower": self.plan.lower,
                        "upper_band": list(self.upper_band),
                        "lower_band": list(self.lower_band),
                    },
                    "trace": trace,
                    "manual": manual,
                    "applied": before != st,
                    "v2_reject": v2_reject_reason,
                },
            )
        )
        if before != st:
            self.engaged = True
            self._reviews.append((len(self._bars), self.ep.steps[-1], before, deepcopy(st)))
        return True

    def _passive_R(self, st, bars):
        """V2 counterfactual passive simulation using honest V2 fills and exits."""
        st = deepcopy(st)
        pos, order = st.position, st.pending
        if not (pos or order):
            return 0.0
        tp1_box: list[int] = []
        for bar in bars:
            t = int(bar["time"])
            if pos is None:
                filled, fill_px, _ = fill_price_v2(order, bar)
                if not filled:
                    continue
                buy = order.side == "buy"
                if (buy and fill_px <= order.sl) or (not buy and fill_px >= order.sl):
                    return -1.0
                st.risk = abs(fill_px - order.sl)
                pos = Position(order.side, fill_px, order.sl, order.tp1, order.tp2, initial_risk=st.risk)
                done, px, outcome = entry_bar_exit_v2(pos, order, bar, t, tp1_time_box=tp1_box)
            else:
                done, px, outcome = exit_hit_v2(pos, bar, t, tp1_time_box=tp1_box)
            if done:
                break
        else:
            if pos is None:
                return 0.0
            px, outcome = float(bars[-1]["close"]), "超时平仓"
        from sim.engine import _final_R
        return _final_R(pos, px, st.risk, outcome) - self.costs.cost_R(pos, px, st.risk)


def run_episode_v2(
    df: pd.DataFrame,
    decider,
    episode_id: str,
    start_index: int,
    *,
    costs: ExecutionCosts | None = None,
    fund_times: np.ndarray | None = None,
    fund_rates: np.ndarray | None = None,
    reject_marketable_limit: bool = False,
) -> tuple[Episode, dict[str, Any]]:
    r = EpisodeRunnerV2(
        decider,
        episode_id,
        costs=costs or ExecutionCosts(commission=5.0),
        fund_times=fund_times,
        fund_rates=fund_rates,
        reject_marketable_limit=reject_marketable_limit,
    )
    r.begin(df, start_index - 1)
    j = start_index
    while not r.done and j < len(df):
        r.feed(df, j)
        j += 1
    r.finish_data_end()
    if r.ep is None:
        row = df.iloc[min(start_index, len(df) - 1)]
        r._make_ep(start_index, int(row["time"]), float(row["atr"]))
        r._finish("多次跳过无机会")
    return r.ep, r.v2_meta
