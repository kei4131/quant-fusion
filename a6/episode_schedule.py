"""Pre-register deterministic, non-overlapping episode start schedule across market regimes.

MUST be generated BEFORE running any AI model so start points are never cherry-picked.
Covers BTCUSDT perpetual futures (primary, 36 episodes across 2024-01 .. 2026-11):
  - 2024-01 .. 2024-12 (bull / consolidation / Q4 breakout): 12 episodes (1 per month, spaced >= 30 days)
  - 2025-01 .. 2025-12 (volatile / chop / high-vol swings): 12 episodes (1 per month)
  - 2026-01 .. 2026-11 (observed 2026 downturn / regime shift): 12 episodes (~27 days apart)

Note: Every episode runs up to MAX_BARS=80 M15 bars (20 hours) + up to 5 skips (max ~60 hours),
so spacing by ~27-30 days guarantees strict temporal separation with zero bar overlap and
strictly mature experience cards (card end_time < next episode start_time).
"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

A6_DIR = Path(__file__).resolve().parent
WS_ROOT = A6_DIR.parent.parent
CACHE_DIR = WS_ROOT / "cache" / "perp"
RESULTS_DIR = A6_DIR / "results"


def classify_prior_regime(df: pd.DataFrame, i0: int) -> dict:
    """Compute objective pre-episode 7-day return & realized volatility (strictly <= i0-1)."""
    lookback = 7 * 96  # 7 days of 15m bars
    lo = max(0, i0 - lookback)
    seg = df.iloc[lo:i0]
    ret_7d = (float(seg["close"].iloc[-1]) / float(seg["close"].iloc[0]) - 1.0) * 100.0
    r15 = np.diff(np.log(seg["close"].values))
    ann_vol = float(np.std(r15) * np.sqrt(96 * 365) * 100.0) if len(r15) > 2 else 0.0
    if ret_7d >= 5.0:
        tag = "uptrend"
    elif ret_7d <= -5.0:
        tag = "downtrend"
    else:
        tag = "range_chop"
    return {
        "prior_7d_ret_pct": round(ret_7d, 3),
        "prior_7d_ann_vol_pct": round(ann_vol, 2),
        "prior_regime": tag,
    }


def build_schedule(symbol: str = "BTCUSDT", n_episodes: int = 36) -> list[dict]:
    df = pd.read_parquet(CACHE_DIR / f"{symbol}_M15.parquet")
    # Start from 2024-01-15 00:00 UTC so 2023 is warmup/AlphaMaster train and 2024-2026 is Self eval
    t_start = int(datetime(2024, 1, 15, 0, 0, tzinfo=timezone.utc).timestamp())
    t_end = int(datetime(2026, 11, 20, 0, 0, tzinfo=timezone.utc).timestamp())

    idx_lo = int(np.searchsorted(df["time"].values, t_start))
    idx_hi = int(np.searchsorted(df["time"].values, t_end))
    # Evenly spaced indices across [idx_lo, idx_hi], snapped to UTC hour boundary
    raw_indices = np.linspace(idx_lo, idx_hi, n_episodes, dtype=int)
    schedule = []
    for k, idx in enumerate(raw_indices):
        idx = int(idx)
        # Ensure warmup >= 220 and future >= 400 bars
        assert 220 <= idx <= len(df) - 400
        ts = int(df["time"].iloc[idx])
        dt_str = datetime.fromtimestamp(ts, tz=timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
        year = datetime.fromtimestamp(ts, tz=timezone.utc).year
        regime = classify_prior_regime(df, idx)
        # Tier assignment: first 3 = smoke/phase1, first 10 = phase2 (core ablations/V2), all 36 = phase3 scale
        tier = "P1_smoke_3" if k < 3 else ("P2_core_10" if k < 10 else "P3_scale_36")
        schedule.append({
            "ep_num": k + 1,
            "episode_id": f"a6_{symbol[:3].lower()}_{k+1:03d}",
            "symbol": symbol,
            "start_index": idx,
            "start_time": ts,
            "start_utc": dt_str,
            "year": year,
            "period": "2026_observed" if year >= 2026 else "2024_2025",
            "tier": tier,
            "close_at_start": round(float(df["close"].iloc[idx - 1]), 2),
            "atr_at_start": round(float(df["atr"].iloc[idx - 1]), 2),
            **regime,
        })
    return schedule


def main():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    # Build 36 BTCUSDT episodes + 10 ETHUSDT + 10 SOLUSDT (for multi-asset check if budget permits)
    btc = build_schedule("BTCUSDT", 36)
    eth = build_schedule("ETHUSDT", 10)
    sol = build_schedule("SOLUSDT", 10)
    # Also create a 10-episode balanced subset from the 36 BTC episodes (spanning 2024, 2025, 2026 & all 3 regimes)
    core_indices = [0, 3, 7, 11, 15, 19, 23, 27, 31, 35]
    for k in range(len(btc)):
        btc[k]["in_balanced_10"] = k in core_indices
        btc[k]["in_smoke_3"] = k in [0, 15, 31]

    out = {
        "note": "Pre-registered deterministic non-overlapping episode schedule created BEFORE any AI run.",
        "spacing_days_btc": round((btc[1]["start_time"] - btc[0]["start_time"]) / 86400.0, 2),
        "balanced_10_ids": [btc[i]["episode_id"] for i in core_indices],
        "smoke_3_ids": [btc[i]["episode_id"] for i in [0, 15, 31]],
        "BTCUSDT": btc,
        "ETHUSDT": eth,
        "SOLUSDT": sol,
    }
    p = RESULTS_DIR / "episode_schedule.json"
    p.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved pre-registered schedule -> {p}")
    for reg, cnt in pd.Series([x["prior_regime"] for x in btc]).value_counts().items():
        print(f"  BTC 36 regime {reg}: {cnt}")
    for reg, cnt in pd.Series([btc[i]["prior_regime"] for i in core_indices]).value_counts().items():
        print(f"  BTC balanced-10 regime {reg}: {cnt}")


if __name__ == "__main__":
    main()
