"""A6 Perpetual Futures Data Loader & Orderflow SQLite Builder.

Downloads and caches real Binance USD-M Perpetual Futures:
  - 15m klines (with trade_count and taker_buy_base_asset_volume for native microstructure replay)
  - 1h klines (aggregated identically from 15m or verified against 1h archive)
  - fundingRate archives (exact calc_time, funding_interval_hours, last_funding_rate)

Cache stays OUTSIDE git (under EXT-03-A6 workspace cache/perp/).
Generates a reproducible manifest with SHA-256 checksums in a6/results/data_manifest.json.
"""
from __future__ import annotations

import concurrent.futures as cf
import hashlib
import io
import json
import os
import sys
import zipfile
from datetime import datetime, timezone
from pathlib import Path
import urllib.request
import urllib.error

import numpy as np
import pandas as pd

A6_DIR = Path(__file__).resolve().parent
REPO_ROOT = A6_DIR.parent
WS_ROOT = REPO_ROOT.parent
CACHE_DIR = WS_ROOT / "cache" / "perp"
RESULTS_DIR = A6_DIR / "results"

SYMBOLS = ["BTCUSDT", "ETHUSDT", "SOLUSDT"]
# Months from 2023-01 through 2026-11 (we check dynamically up to current month; missing future months skipped cleanly)
BASE_URL = "https://data.binance.vision/data/futures/um/monthly"


def month_list(start_ym: str = "2023-01", end_ym: str = "2026-12") -> list[str]:
    sy, sm = map(int, start_ym.split("-"))
    ey, em = map(int, end_ym.split("-"))
    out = []
    y, m = sy, sm
    while (y, m) <= (ey, em):
        out.append(f"{y:04d}-{m:02d}")
        m += 1
        if m > 12:
            m = 1
            y += 1
    return out


def download_zip(url: str, dst: Path, timeout: int = 30) -> tuple[str, str]:
    if dst.exists() and dst.stat().st_size > 100:
        return "cached", str(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = resp.read()
        tmp = dst.with_suffix(".tmp")
        tmp.write_bytes(data)
        tmp.replace(dst)
        return "downloaded", str(dst)
    except urllib.error.HTTPError as e:
        if e.code == 404:
            return "404", url
        return f"http_{e.code}", url
    except Exception as e:
        return f"err:{e}", url


def fetch_symbol_data(symbol: str, months: list[str], max_workers: int = 8) -> dict:
    raw_kline_dir = CACHE_DIR / "raw_15m" / symbol
    raw_fund_dir = CACHE_DIR / "raw_funding" / symbol
    raw_kline_dir.mkdir(parents=True, exist_ok=True)
    raw_fund_dir.mkdir(parents=True, exist_ok=True)

    tasks = []
    with cf.ThreadPoolExecutor(max_workers=max_workers) as ex:
        for ym in months:
            k_url = f"{BASE_URL}/klines/{symbol}/15m/{symbol}-15m-{ym}.zip"
            k_dst = raw_kline_dir / f"{symbol}-15m-{ym}.zip"
            tasks.append(("kline", ym, ex.submit(download_zip, k_url, k_dst)))

            f_url = f"{BASE_URL}/fundingRate/{symbol}/{symbol}-fundingRate-{ym}.zip"
            f_dst = raw_fund_dir / f"{symbol}-fundingRate-{ym}.zip"
            tasks.append(("fund", ym, ex.submit(download_zip, f_url, f_dst)))

        k_ok, f_ok = [], []
        for kind, ym, fut in tasks:
            status, _ = fut.result()
            if status in ("cached", "downloaded"):
                (k_ok if kind == "kline" else f_ok).append(ym)

    return {"symbol": symbol, "kline_months": sorted(k_ok), "funding_months": sorted(f_ok)}


def read_zip_csv(zip_path: Path) -> pd.DataFrame:
    with zipfile.ZipFile(zip_path) as zf:
        csv_name = zf.namelist()[0]
        raw = zf.read(csv_name)
    first_line = raw.splitlines()[0].decode("utf-8", errors="ignore")
    has_header = any(ch.isalpha() for ch in first_line.split(",")[0])
    return pd.read_csv(io.BytesIO(raw), header=0 if has_header else None)


def build_symbol_parquet(symbol: str) -> dict:
    raw_kline_dir = CACHE_DIR / "raw_15m" / symbol
    raw_fund_dir = CACHE_DIR / "raw_funding" / symbol
    zips = sorted(raw_kline_dir.glob(f"{symbol}-15m-*.zip"))
    if not zips:
        raise RuntimeError(f"No 15m kline zips found for {symbol}")

    frames = []
    for zp in zips:
        df = read_zip_csv(zp)
        df = df.iloc[:, :10].copy()
        df.columns = [
            "open_time", "open", "high", "low", "close", "volume",
            "close_time", "quote_volume", "count", "taker_buy_volume",
        ]
        frames.append(df)
    m15 = pd.concat(frames, ignore_index=True)
    m15["open_time"] = m15["open_time"].astype("int64")
    # Convert ms -> s
    m15["time"] = (m15["open_time"] // 1000).astype("int64")
    for c in ["open", "high", "low", "close", "volume", "quote_volume", "taker_buy_volume"]:
        m15[c] = m15[c].astype("float64")
    m15["count"] = m15["count"].astype("int64")
    m15 = m15.drop_duplicates(subset=["time"]).sort_values("time").reset_index(drop=True)

    # Check continuity
    diffs = np.diff(m15["time"].values)
    gaps = int((diffs != 900).sum())
    if gaps > 0:
        # Reindex on exact 15m grid if any tiny exchange maintenance gap exists, marking is_filled
        full_t = np.arange(m15["time"].iloc[0], m15["time"].iloc[-1] + 900, 900, dtype=np.int64)
        m15 = m15.set_index("time").reindex(full_t)
        m15["is_gap_filled"] = m15["close"].isna().astype(int)
        m15["close"] = m15["close"].ffill()
        for c in ["open", "high", "low"]:
            m15[c] = m15[c].fillna(m15["close"])
        for c in ["volume", "quote_volume", "taker_buy_volume", "count"]:
            m15[c] = m15[c].fillna(0.0)
        m15["count"] = m15["count"].astype("int64")
        m15["open_time"] = m15.index * 1000
        m15["close_time"] = m15["open_time"] + 899999
        m15 = m15.reset_index().rename(columns={"index": "time"})
    else:
        m15["is_gap_filled"] = 0

    # Add tick_volume alias, ema20, atr (matching Self-Evolving_Trader sim/data.py exactly)
    m15["tick_volume"] = m15["volume"]
    m15["ema20"] = m15["close"].ewm(span=20, adjust=False).mean()
    prev_c = m15["close"].shift(1)
    tr = pd.concat([
        m15["high"] - m15["low"],
        (m15["high"] - prev_c).abs(),
        (m15["low"] - prev_c).abs(),
    ], axis=1).max(axis=1)
    m15["atr"] = tr.rolling(14).mean()

    # Build 1h bars from 15m (exact UTC hour alignment, complete 4-bar hours only)
    m15["h1_time"] = (m15["time"] // 3600) * 3600
    g = m15.groupby("h1_time", sort=True)
    h1 = g.agg(
        open=("open", "first"),
        high=("high", "max"),
        low=("low", "min"),
        close=("close", "last"),
        volume=("volume", "sum"),
        quote_volume=("quote_volume", "sum"),
        count=("count", "sum"),
        taker_buy_volume=("taker_buy_volume", "sum"),
        n_bars=("time", "count"),
    ).reset_index().rename(columns={"h1_time": "time"})
    h1 = h1[h1["n_bars"] == 4].drop(columns=["n_bars"]).reset_index(drop=True)
    h1["tick_volume"] = h1["volume"]
    h1["ema20"] = h1["close"].ewm(span=20, adjust=False).mean()
    prev_h = h1["close"].shift(1)
    tr_h = pd.concat([
        h1["high"] - h1["low"],
        (h1["high"] - prev_h).abs(),
        (h1["low"] - prev_h).abs(),
    ], axis=1).max(axis=1)
    h1["atr"] = tr_h.rolling(14).mean()

    # Build funding table
    fzips = sorted(raw_fund_dir.glob(f"{symbol}-fundingRate-*.zip"))
    fframes = []
    for zp in fzips:
        fdf = read_zip_csv(zp)
        # Binance funding CSV columns: calc_time, funding_interval_hours, last_funding_rate
        fdf = fdf.iloc[:, :3].copy()
        fdf.columns = ["calc_time", "funding_interval_hours", "last_funding_rate"]
        fframes.append(fdf)
    fund = pd.concat(fframes, ignore_index=True)
    fund["calc_time"] = fund["calc_time"].astype("int64")
    fund["time"] = ((fund["calc_time"] + 500) // 1000).astype("int64")
    # Snap tiny ms drift (e.g. 00:00:00.001 or 23:59:59.999) to exact minute
    fund["time"] = ((fund["time"] + 30) // 60) * 60
    fund["funding_interval_hours"] = fund["funding_interval_hours"].astype("float64")
    fund["last_funding_rate"] = fund["last_funding_rate"].astype("float64")
    fund = fund.drop_duplicates(subset=["time"]).sort_values("time").reset_index(drop=True)

    # Save parquets
    m15_path = CACHE_DIR / f"{symbol}_M15.parquet"
    h1_path = CACHE_DIR / f"{symbol}_H1.parquet"
    fund_path = CACHE_DIR / f"{symbol}_funding.parquet"
    m15.drop(columns=["h1_time"]).to_parquet(m15_path, index=False)
    h1.to_parquet(h1_path, index=False)
    fund.to_parquet(fund_path, index=False)

    def sha256(p: Path) -> str:
        h = hashlib.sha256()
        with p.open("rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 20), b""):
                h.update(chunk)
        return h.hexdigest()

    return {
        "symbol": symbol,
        "market": "binance_futures_um",
        "m15_rows": int(len(m15)),
        "m15_gaps_filled": gaps,
        "m15_start_utc": datetime.fromtimestamp(int(m15["time"].iloc[0]), tz=timezone.utc).isoformat(),
        "m15_end_utc": datetime.fromtimestamp(int(m15["time"].iloc[-1]), tz=timezone.utc).isoformat(),
        "h1_rows": int(len(h1)),
        "funding_rows": int(len(fund)),
        "funding_start_utc": datetime.fromtimestamp(int(fund["time"].iloc[0]), tz=timezone.utc).isoformat(),
        "funding_end_utc": datetime.fromtimestamp(int(fund["time"].iloc[-1]), tz=timezone.utc).isoformat(),
        "funding_mean_bps": round(float(fund["last_funding_rate"].mean() * 10000), 4),
        "funding_min_bps": round(float(fund["last_funding_rate"].min() * 10000), 4),
        "funding_max_bps": round(float(fund["last_funding_rate"].max() * 10000), 4),
        "funding_intervals": sorted(fund["funding_interval_hours"].dropna().unique().tolist()),
        "m15_sha256": sha256(m15_path),
        "h1_sha256": sha256(h1_path),
        "funding_sha256": sha256(fund_path),
    }


def build_microstructure_db(symbols: list[str] = ("BTCUSDT",)) -> Path:
    """Import perpetual 15m klines into Self-Evolving_Trader native microstructure SQLite DB."""
    self_root = WS_ROOT / "Self-Evolving_Trader"
    if str(self_root) not in sys.path:
        sys.path.insert(0, str(self_root))
    from microstructure import replay

    db_path = CACHE_DIR / "market_perp.sqlite3"
    os.environ["TRADER_SNAPSHOT_DB"] = str(db_path.absolute())

    for sym in symbols:
        m15 = pd.read_parquet(CACHE_DIR / f"{sym}_M15.parquet")
        csv_path = CACHE_DIR / f"{sym}_15m_flow.csv"
        out = pd.DataFrame({
            "open_time": m15["time"] * 1000,
            "open": m15["open"],
            "high": m15["high"],
            "low": m15["low"],
            "close": m15["close"],
            "volume": m15["volume"],
            "close_time": m15["time"] * 1000 + 899999,
            "quote_volume": m15["quote_volume"],
            "count": m15["count"],
            "taker_buy_volume": m15["taker_buy_volume"],
        })
        out.to_csv(csv_path, index=False, header=False)
        n = replay.import_klines(csv_path, "binance", sym, "15m")
        print(f"[microstructure] imported {sym}: {n} rows -> {db_path}")
    return db_path


def main():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    months = month_list("2023-01", "2026-12")
    manifest = {"generated_at": datetime.now(timezone.utc).isoformat(), "source": BASE_URL, "assets": {}}
    for sym in SYMBOLS:
        print(f"=== Fetching {sym} (2023-01 .. 2026-12) ===", flush=True)
        fetched = fetch_symbol_data(sym, months)
        print(f"  kline months: {len(fetched['kline_months'])} ({fetched['kline_months'][0]}..{fetched['kline_months'][-1]})", flush=True)
        print(f"  funding months: {len(fetched['funding_months'])} ({fetched['funding_months'][0]}..{fetched['funding_months'][-1]})", flush=True)
        info = build_symbol_parquet(sym)
        info["kline_months_count"] = len(fetched["kline_months"])
        info["funding_months_count"] = len(fetched["funding_months"])
        manifest["assets"][sym] = info
        print(f"  built parquet: M15={info['m15_rows']} H1={info['h1_rows']} fund={info['funding_rows']} gaps={info['m15_gaps_filled']}", flush=True)

    # Build native microstructure SQLite for all 3 perpetuals
    db_path = build_microstructure_db(SYMBOLS)
    manifest["microstructure_db"] = str(db_path.name)
    out_path = RESULTS_DIR / "data_manifest.json"
    out_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved manifest -> {out_path}")


if __name__ == "__main__":
    main()
