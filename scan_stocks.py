#!/usr/bin/env python3
"""
NSE Midcap 150 & Smallcap 250 Stock Scanner & Buy-Zone Engine (Pro)
Bridges the NSE Sector Rotation Tracker (nse-tracker), NSE Setup Finder, and TradePulse.

Computes:
  - EMA Stack (10/20/50), 20D/63D Relative Strength vs Nifty 500, and RS New High (20D)
  - Volatility Contraction Ratio (VCP = ATR10 / ATR30) & 20D Liquidity (₹ Cr)
  - 52-Week High Proximity (% off 52W High)
  - 5 Strategy Tags: Breakout Ready, EMA Pullback, RS Leader, Darvas / 52W, Pocket Pivot (+ Extended)
  - Actionable Buy Zones, 1.5x ATR / Base Low Initial Stops, 2R/3R Targets & TradePulse URLs
"""

from __future__ import annotations

import argparse
import io
import json
import math
import os
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any
from urllib.parse import urlencode
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import requests
import yfinance as yf

IST = ZoneInfo("Asia/Kolkata")

DEFAULT_TRACKER_URL = os.getenv(
    "TRACKER_BASE_URL",
    "https://sagar786rawat-coder.github.io/nse-tracker",
)
DEFAULT_TRADEPULSE_URL = os.getenv(
    "TRADEPULSE_BASE_URL",
    "https://sagar786rawat-coder.github.io/tradepulse",
)

UNIVERSE_SOURCES = {
    "NIFTY NEXT 50": [
        "https://www.niftyindices.com/IndexConstituent/ind_niftynext50list.csv",
        "https://nsearchives.nseindia.com/content/indices/ind_niftynext50list.csv",
    ],
    "NIFTY MIDCAP 150": [
        "https://www.niftyindices.com/IndexConstituent/ind_niftymidcap150list.csv",
        "https://nsearchives.nseindia.com/content/indices/ind_niftymidcap150list.csv",
    ],
    "NIFTY SMALLCAP 250": [
        "https://www.niftyindices.com/IndexConstituent/ind_niftysmallcap250list.csv",
        "https://nsearchives.nseindia.com/content/indices/ind_niftysmallcap250list.csv",
    ],
    "NIFTY MICROCAP 250": [
        "https://www.niftyindices.com/IndexConstituent/ind_niftymicrocap250_list.csv",
        "https://nsearchives.nseindia.com/content/indices/ind_niftymicrocap250_list.csv",
    ],
}

NSE_PRICE_BAND_URL = "https://nsearchives.nseindia.com/content/equities/sec_list.csv"
MIN_CIRCUIT_BAND_PCT = float(os.getenv("MIN_CIRCUIT_BAND_PCT", "10.0"))

HTTP_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"
    ),
    "Accept": "text/csv,application/json,text/plain,*/*",
    "Referer": "https://www.niftyindices.com/",
}

INDUSTRY_TO_SECTOR_MAP: dict[str, list[str]] = {
    "Financial Services": ["NIFTY FIN SERVICE", "NIFTY BANK", "NIFTY PSU BANK", "NIFTY PVT BANK", "FINANCIAL"],
    "Information Technology": ["NIFTY IT", "IT"],
    "Automobile and Auto Components": ["NIFTY AUTO", "AUTO"],
    "Healthcare": ["NIFTY PHARMA", "NIFTY HEALTHCARE", "PHARMA", "HEALTHCARE"],
    "Fast Moving Consumer Goods": ["NIFTY FMCG", "FMCG"],
    "Metals & Mining": ["NIFTY METAL", "METAL"],
    "Oil Gas & Consumable Fuels": ["NIFTY ENERGY", "NIFTY OIL & GAS", "ENERGY"],
    "Power": ["NIFTY ENERGY", "NIFTY INFRA", "ENERGY", "POWER"],
    "Realty": ["NIFTY REALTY", "REALTY"],
    "Media Entertainment & Publication": ["NIFTY MEDIA", "MEDIA"],
    "Consumer Durables": ["NIFTY CONSUMER DURABLES", "CONSUMER DURABLES"],
    "Consumer Services": ["NIFTY CONSUMPTION", "CONSUMPTION", "CONSUMER"],
    "Capital Goods": ["NIFTY CAPITAL GOODS", "NIFTY INFRA", "NIFTY PSE", "NIFTY INDIA DEFENCE", "INFRA"],
    "Construction": ["NIFTY INFRA", "NIFTY REALTY", "INFRA"],
    "Construction Materials": ["NIFTY INFRA", "NIFTY COMMODITIES", "INFRA"],
    "Chemicals": ["NIFTY COMMODITIES", "NIFTY PHARMA", "CHEMICALS"],
    "Telecommunication": ["NIFTY INFRA", "NIFTY IT", "TELECOM"],
    "Services": ["NIFTY INFRA", "NIFTY CONSUMPTION", "SERVICES"],
    "Textiles": ["NIFTY CONSUMPTION", "TEXTILES"],
    "Diversified": ["NIFTY INFRA", "NIFTY COMMODITIES"],
    "Forest Materials": ["NIFTY COMMODITIES"],
}

MIN_TURNOVER_CR = float(os.getenv("MIN_TURNOVER_CR", "5.0"))
MIN_PRICE = float(os.getenv("MIN_PRICE", "50.0"))
BREAKOUT_RS_MIN = float(os.getenv("BREAKOUT_RS_MIN", "70.0"))
PULLBACK_RS_MIN = float(os.getenv("PULLBACK_RS_MIN", "75.0"))
MAX_RISK_PCT = float(os.getenv("MAX_RISK_PCT", "9.0"))
BATCH_SIZE = int(os.getenv("YF_BATCH_SIZE", "50"))


def load_json_source(local_path: Path | None, remote_url: str) -> dict[str, Any] | None:
    if local_path and local_path.exists():
        try:
            return json.loads(local_path.read_text(encoding="utf-8"))
        except Exception as exc:
            print(f"[WARN] Could not parse local {local_path}: {exc}")
    try:
        resp = requests.get(remote_url, headers=HTTP_HEADERS, timeout=20)
        if resp.ok:
            return resp.json()
    except Exception as exc:
        print(f"[WARN] Could not fetch {remote_url}: {exc}")
    return None


def load_csv_source(local_path: Path | None, remote_url: str) -> pd.DataFrame | None:
    if local_path and local_path.exists():
        try:
            return pd.read_csv(local_path)
        except Exception as exc:
            print(f"[WARN] Could not parse local {local_path}: {exc}")
    try:
        resp = requests.get(remote_url, headers=HTTP_HEADERS, timeout=20)
        if resp.ok and len(resp.text.strip()) > 0:
            return pd.read_csv(io.StringIO(resp.text))
    except Exception as exc:
        print(f"[WARN] Could not fetch {remote_url}: {exc}")
    return None


def extract_tracker_context(
    tracker_dir: Path | None,
    tracker_url: str,
    sector_override: list[str] | None = None,
) -> dict[str, Any]:
    meta = load_json_source(
        tracker_dir / "last_updated.json" if tracker_dir else None,
        f"{tracker_url.rstrip('/')}/last_updated.json",
    ) or {}
    eod_df = load_csv_source(
        tracker_dir / "eod_data.csv" if tracker_dir else None,
        f"{tracker_url.rstrip('/')}/eod_data.csv",
    )

    regime = str(
        meta.get("regime")
        or meta.get("market_regime")
        or meta.get("tradepulse_regime", {}).get("status", "")
    ).upper()
    regime_score = meta.get("regime_score") or meta.get("tradepulse_regime", {}).get("score")

    if regime not in {"GREEN", "YELLOW", "RED"}:
        if isinstance(regime_score, (int, float)):
            regime = "GREEN" if regime_score >= 7 else ("YELLOW" if regime_score >= 4 else "RED")
        else:
            regime = "GREEN"

    leading_sectors: list[str] = []
    if sector_override:
        leading_sectors = [s.strip().upper() for s in sector_override if s.strip()]
    else:
        for key in ("leading_sectors", "top_sectors", "active_sectors"):
            if isinstance(meta.get(key), list) and meta[key]:
                leading_sectors = [str(s).strip().upper() for s in meta[key]]
                break
        if not leading_sectors and eod_df is not None and not eod_df.empty:
            leading_sectors = derive_top_sectors_from_eod(eod_df, regime)

    size_multiplier = {"GREEN": 1.0, "YELLOW": 0.5, "RED": 0.0}[regime]

    return {
        "regime": regime,
        "regime_score": regime_score,
        "size_multiplier": size_multiplier,
        "leading_sectors": leading_sectors,
        "tracker_updated": meta.get("last_updated") or meta.get("updated_at"),
    }


def derive_top_sectors_from_eod(eod_df: pd.DataFrame, regime: str) -> list[str]:
    cols_lower = {c.lower(): c for c in eod_df.columns}
    exclude_keywords = ("NIFTY 50", "NIFTY 100", "NIFTY NEXT 50", "MIDCAP", "SMALLCAP", "VIX", "GOLD", "SILVER")

    name_col = cols_lower.get("sector") or cols_lower.get("name") or cols_lower.get("index") or cols_lower.get("symbol")
    quad_col = cols_lower.get("quadrant") or cols_lower.get("rrg_quadrant")
    ret20_col = cols_lower.get("ret_20d") or cols_lower.get("return_20d") or cols_lower.get("20d_return")

    if name_col and quad_col:
        mask = eod_df[quad_col].astype(str).str.upper().isin(["LEADING", "IMPROVING"])
        candidates = eod_df.loc[mask, name_col].astype(str).str.upper().tolist()
        filtered = [c for c in candidates if not any(k in c for k in exclude_keywords)]
        if filtered:
            return filtered[:2] if regime == "YELLOW" else filtered[:6]

    if name_col and ret20_col:
        df_s = eod_df.copy()
        df_s[ret20_col] = pd.to_numeric(df_s[ret20_col], errors="coerce")
        df_s = df_s.dropna(subset=[ret20_col]).sort_values(ret20_col, ascending=False)
        candidates = [
            str(x).upper()
            for x in df_s[name_col].tolist()
            if not any(k in str(x).upper() for k in exclude_keywords)
        ]
        if candidates:
            return candidates[:2] if regime == "YELLOW" else candidates[:5]

    if len(eod_df) >= 21:
        numeric_cols = eod_df.select_dtypes(include=[np.number]).columns.tolist()
        scores: list[tuple[str, float]] = []
        for col in numeric_cols:
            up = col.upper()
            if any(k in up for k in exclude_keywords):
                continue
            series = eod_df[col].dropna()
            if len(series) < 21:
                continue
            ret_20 = (series.iloc[-1] / series.iloc[-21] - 1.0) * 100.0
            ema_20 = series.ewm(span=20, adjust=False).mean().iloc[-1]
            if series.iloc[-1] > ema_20:
                scores.append((up, ret_20))
        scores.sort(key=lambda item: item[1], reverse=True)
        top_n = 2 if regime == "YELLOW" else 5
        return [s[0] for s in scores[:top_n]]

    return []


def load_universe(cache_path: Path, refresh: bool = False) -> pd.DataFrame:
    frames: list[pd.DataFrame] = []

    if not refresh and cache_path.exists():
        age_days = (time.time() - cache_path.stat().st_mtime) / 86400.0
        if age_days < 7.0:
            cached = pd.read_csv(cache_path)
            if (
                not cached.empty
                and {"Symbol", "Industry", "CapTier"}.issubset(cached.columns)
                and "NIFTY MICROCAP 250" in set(cached["CapTier"].astype(str))
                and "NIFTY NEXT 50" in set(cached["CapTier"].astype(str))
            ):
                return cached

    for tier, urls in UNIVERSE_SOURCES.items():
        fetched = None
        for url in urls:
            try:
                resp = requests.get(url, headers=HTTP_HEADERS, timeout=25)
                if resp.ok and "Symbol" in resp.text:
                    df = pd.read_csv(io.StringIO(resp.text))
                    df["CapTier"] = tier
                    fetched = df
                    break
            except Exception as exc:
                print(f"[WARN] Failed fetching {tier} from {url}: {exc}")
        if fetched is not None:
            frames.append(fetched)

    if frames:
        combined = pd.concat(frames, ignore_index=True)
        combined["Symbol"] = combined["Symbol"].astype(str).str.strip().str.upper()
        combined["Industry"] = combined["Industry"].astype(str).str.strip()
        if "Company Name" not in combined.columns:
            combined["Company Name"] = combined["Symbol"]
        combined = combined[~combined["Symbol"].str.contains("DUMMY| ", regex=True)]
        combined = combined.drop_duplicates(subset=["Symbol"], keep="first")
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        combined[["Symbol", "Company Name", "Industry", "CapTier"]].to_csv(cache_path, index=False)
        return combined[["Symbol", "Company Name", "Industry", "CapTier"]]

    if cache_path.exists():
        print("[WARN] Live NSE constituent fetch failed; falling back to cached universe.csv")
        return pd.read_csv(cache_path)

    raise RuntimeError(
        "Unable to load Nifty Midcap 150 / Smallcap 250 constituents from NSE and no cached data/universe.csv exists."
    )


def fetch_nse_price_bands() -> dict[str, tuple[str, str]]:
    """
    Fetch official NSE sec_list.csv returning {SYMBOL: (series, band_str)}.
    Excludes < 10% circuit stocks (2% / 5% bands and BE/BZ/ST Trade-to-Trade series).
    """
    try:
        resp = requests.get(NSE_PRICE_BAND_URL, headers=HTTP_HEADERS, timeout=25)
        if resp.ok and "Band" in resp.text:
            df = pd.read_csv(io.StringIO(resp.text))
            bands: dict[str, tuple[str, str]] = {}
            for row in df.itertuples(index=False):
                sym = str(getattr(row, "Symbol", "")).strip().upper()
                ser = str(getattr(row, "Series", "")).strip().upper()
                band = str(getattr(row, "Band", "")).strip()
                if not sym:
                    continue
                # Prefer EQ row if symbol appears in multiple series
                if sym not in bands or ser == "EQ":
                    bands[sym] = (ser, band)
            print(f"[INFO] Loaded official NSE price bands for {len(bands)} securities.")
            return bands
    except Exception as exc:
        print(f"[WARN] Could not fetch NSE sec_list.csv price bands: {exc}")
    return {}


def is_eligible_circuit_band(symbol: str, price_bands: dict[str, tuple[str, str]]) -> tuple[bool, str]:
    """Return (eligible, display_band). Rejects <10% bands (2%, 5%) and non-EQ T2T series."""
    if not price_bands or symbol not in price_bands:
        return True, "N/A"
    ser, band = price_bands[symbol]
    if ser != "EQ":
        return False, f"{ser} ({band}%)"
    if band.lower() == "no band":
        return True, "No Band"
    try:
        band_val = float(band)
        return (band_val >= MIN_CIRCUIT_BAND_PCT), f"{int(band_val)}%"
    except ValueError:
        return True, band


def has_low_circuit_locks(df: pd.DataFrame) -> bool:
    """Fallback OHLCV detector if NSE sec_list.csv is unavailable: flags >=2 sessions locked at ~2% or ~5%."""
    if len(df) < 25:
        return False
    win = df.iloc[-60:].copy()
    prev_c = win["Close"].shift(1)
    pct_chg = ((win["Close"] - prev_c) / prev_c).abs() * 100.0
    rng_pct = ((win["High"] - win["Low"]) / prev_c).abs() * 100.0
    locked_low_band = (
        ((pct_chg >= 1.85) & (pct_chg <= 2.15) & (rng_pct <= 0.5))
        | ((pct_chg >= 4.80) & (pct_chg <= 5.15) & (rng_pct <= 1.0))
        | ((win["High"] == win["Low"]) & (pct_chg >= 1.80) & (pct_chg <= 5.20))
    )
    return int(locked_low_band.sum()) >= 2


def industry_to_primary_sector(industry: str) -> str:
    tags = INDUSTRY_TO_SECTOR_MAP.get(industry)
    return tags[0] if tags else industry.upper()


def industry_matches_leading_sectors(industry: str, leading_sectors: list[str]) -> bool:
    if not leading_sectors:
        return True
    mapped_tags = INDUSTRY_TO_SECTOR_MAP.get(industry, [industry.upper()])
    for sector in leading_sectors:
        s_up = sector.upper()
        for tag in mapped_tags:
            if tag in s_up or s_up in tag:
                return True
    return False


def download_ohlcv_batch(tickers: list[str], period: str = "18mo") -> dict[str, pd.DataFrame]:
    results: dict[str, pd.DataFrame] = {}
    for i in range(0, len(tickers), BATCH_SIZE):
        chunk = tickers[i : i + BATCH_SIZE]
        try:
            raw = yf.download(
                tickers=chunk,
                period=period,
                interval="1d",
                group_by="ticker",
                auto_adjust=True,
                progress=False,
                threads=True,
            )
            if raw.empty:
                continue
            if len(chunk) == 1:
                df = raw.dropna(subset=["Close"]).copy()
                if not df.empty:
                    results[chunk[0]] = df
            else:
                for t in chunk:
                    if t in raw.columns.get_level_values(0):
                        df = raw[t].dropna(subset=["Close"]).copy()
                        if not df.empty:
                            results[t] = df
        except Exception as exc:
            print(f"[WARN] Batch download error ({i}..{i + len(chunk)}): {exc}")
        time.sleep(0.4)
    return results


def fetch_benchmark_series() -> tuple[pd.Series | None, float, float]:
    """Fetch Nifty 500 (^CRSLDX, fallback ^NSEI) 1Y close series + 20D/63D returns."""
    for symbol in ("^CRSLDX", "^NSEI"):
        try:
            df = yf.download(symbol, period="1y", interval="1d", auto_adjust=True, progress=False)
            if isinstance(df.columns, pd.MultiIndex):
                df.columns = df.columns.get_level_values(0)
            close = df["Close"].dropna()
            if len(close) >= 64:
                ret20 = float((close.iloc[-1] / close.iloc[-21] - 1.0) * 100.0)
                ret63 = float((close.iloc[-1] / close.iloc[-64] - 1.0) * 100.0)
                return close, ret20, ret63
        except Exception:
            continue
    return None, 0.0, 0.0


def compute_atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
    high = df["High"]
    low = df["Low"]
    prev_close = df["Close"].shift(1)
    tr = pd.concat(
        [(high - low), (high - prev_close).abs(), (low - prev_close).abs()],
        axis=1,
    ).max(axis=1)
    return tr.rolling(window=period).mean()


def compute_supertrend_sma(df: pd.DataFrame, period: int = 10, mult: float = 3.0) -> tuple[float, int]:
    """Standard SuperTrend(period, mult) using SMA ATR — matches Champion Dual Trail."""
    close = df["Close"].to_numpy(dtype=float)
    high = df["High"].to_numpy(dtype=float)
    low = df["Low"].to_numpy(dtype=float)
    atr = compute_atr(df, period).to_numpy(dtype=float)
    n = len(close)
    if n < period + 2:
        return round(float(low[-1]), 2), 1

    hl2 = (high + low) / 2.0
    upper_basic = hl2 + mult * atr
    lower_basic = hl2 - mult * atr
    upper = upper_basic.copy()
    lower = lower_basic.copy()
    direction = np.ones(n, dtype=int)

    for i in range(1, n):
        if np.isnan(atr[i]):
            continue
        if np.isnan(upper[i - 1]):
            upper[i] = upper_basic[i]
        elif upper_basic[i] < upper[i - 1] or close[i - 1] > upper[i - 1]:
            upper[i] = upper_basic[i]
        else:
            upper[i] = upper[i - 1]

        if np.isnan(lower[i - 1]):
            lower[i] = lower_basic[i]
        elif lower_basic[i] > lower[i - 1] or close[i - 1] < lower[i - 1]:
            lower[i] = lower_basic[i]
        else:
            lower[i] = lower[i - 1]

        if direction[i - 1] == 1:
            direction[i] = -1 if close[i] < lower[i] else 1
        else:
            direction[i] = 1 if close[i] > upper[i] else -1

    val = lower[-1] if direction[-1] == 1 else upper[-1]
    if np.isnan(val):
        val = float(low[-1])
    return round(float(val), 2), int(direction[-1])


def compute_top_trader_score(item: dict[str, Any], leading_sectors: list[str]) -> tuple[int, str]:
    """
    Unified 0-100 Top-Trader Setup Score (Minervini / O'Neil / Qullamaggie):
      1. Relative Strength Leadership : 30 pts (RS Rank 0-25 + RS New High 5)
      2. Trend & VCP Tightness        : 25 pts (Stage 2 +8, VCP +12, <=8% above 20-EMA +5)
      3. Institutional Volume         : 20 pts (20D U/D Vol +10, Action-day vol +10)
      4. 52W High & Base Quality      : 15 pts (52W proximity +8, Base duration +7)
      5. Leading Sector Tailwind      : 10 pts (Leading sector +10, else +3)
    """
    if item.get("setup_type") == "Extended":
        return 45, "WAIT"

    # 1. RS Leadership (0-30)
    rs_rank = float(item.get("rs_rank", 60.0))
    rs_pts = min(25.0, max(0.0, (rs_rank - 65.0) * (25.0 / 35.0)))
    if item.get("rs_new_high"):
        rs_pts += 5.0

    # 2. Trend & Tightness (0-25)
    # Breakouts/Darvas: reward VCP contraction; EMA Pullbacks: reward tight stop risk (post-breakout ATR10 is naturally > ATR30)
    stage2_pts = 8.0 if item.get("stage2") else 0.0
    stype = item.get("setup_type", "")
    if stype == "EMA Pullback":
        rk = float(item.get("risk_pct", 6.0))
        tight_pts = 12.0 if rk <= 4.5 else (9.0 if rk <= 5.5 else (5.0 if rk <= 6.5 else 2.0))
    else:
        vcp = float(item.get("vcp_ratio", 1.0))
        tight_pts = 12.0 if vcp <= 0.75 else (9.0 if vcp <= 0.85 else (5.0 if vcp <= 0.95 else 1.0))
    dist20 = float(item.get("dist_from_ema20_pct", 5.0))
    ext_pts = 5.0 if dist20 <= 4.0 else (3.0 if dist20 <= 8.0 else 0.0)
    trend_pts = stage2_pts + tight_pts + ext_pts

    # 3. Institutional Volume (0-20)
    # Pre-breakout coil inside Darvas/VCP box or EMA Pullback: reward quiet volume dry-up (<= 0.85x)
    # Active breakout above pivot or Pocket Pivot: reward institutional volume surge (>= 1.5x)
    ud = float(item.get("ud_vol_ratio", 1.0))
    ud_pts = 10.0 if ud >= 1.50 else (7.0 if ud >= 1.25 else (4.0 if ud >= 1.05 else 0.0))
    vol = float(item.get("vol_ratio", 1.0))
    dist_piv = float(item.get("dist_from_pivot_pct", 0.0))
    is_quiet_coil = stype in {"Darvas / 52W", "Breakout Ready"} and dist_piv < 0.0
    if stype == "EMA Pullback" or is_quiet_coil:
        act_vol_pts = 10.0 if vol <= 0.85 else (7.0 if vol <= 1.05 else 3.0)
    else:
        act_vol_pts = 10.0 if (vol >= 1.50 or item.get("volume_confirmed")) else (7.0 if vol >= 1.20 else 3.0)
    vol_pts = ud_pts + act_vol_pts

    # 4. 52W High Proximity & Base Quality (0-15)
    off52 = float(item.get("pct_off_52w", -20.0))
    hi_pts = 8.0 if off52 >= -5.0 else (6.0 if off52 >= -12.0 else (3.0 if off52 >= -20.0 else 0.0))
    bw = int(item.get("base_weeks", 2))
    base_pts = 7.0 if bw >= 6 else (5.0 if bw >= 4 else (3.0 if bw >= 2 else 1.0))
    struct_pts = hi_pts + base_pts

    # 5. Leading Sector Tailwind (0-10)
    sec_tag = str(item.get("sector_tag", "")).upper()
    ind_str = str(item.get("industry", "")).upper()
    in_lead = any(
        sec.replace("NIFTY ", "").upper() in sec_tag or sec.replace("NIFTY ", "").upper() in ind_str
        for sec in (leading_sectors or [])
    )
    sec_pts = 10.0 if in_lead else 3.0

    total = int(round(min(100.0, rs_pts + trend_pts + vol_pts + struct_pts + sec_pts)))
    is_micro = str(item.get("book", "CORE")).upper() == "MICROCAP"
    is_aplus = total >= (78 if is_micro else 82) and rs_rank >= (85.0 if is_micro else 88.0) and bool(item.get("stage2"))
    grade = "A+" if is_aplus else ("A" if total >= 68 else "B")
    return total, grade


def analyze_stock(
    symbol: str,
    company: str,
    industry: str,
    cap_tier: str,
    df: pd.DataFrame,
    bench_series: pd.Series | None,
    bench_ret20: float,
    bench_ret63: float,
    price_band: str = "N/A",
) -> dict[str, Any] | None:
    if len(df) < 70:
        return None

    close = df["Close"]
    high = df["High"]
    low = df["Low"]
    open_ = df["Open"]
    volume = df["Volume"]

    last_close = float(close.iloc[-1])
    last_open = float(open_.iloc[-1])
    last_low = float(low.iloc[-1])
    if last_close < MIN_PRICE or math.isnan(last_close):
        return None

    avg_vol_20 = float(volume.iloc[-20:].mean())
    turnover_cr = float((close.iloc[-20:] * volume.iloc[-20:]).mean() / 1e7)
    if turnover_cr < MIN_TURNOVER_CR or avg_vol_20 <= 0:
        return None

    ema10 = float(close.ewm(span=10, adjust=False).mean().iloc[-1])
    ema20 = float(close.ewm(span=20, adjust=False).mean().iloc[-1])
    ema50_s = close.ewm(span=50, adjust=False).mean()
    ema50 = float(ema50_s.iloc[-1])
    ema200 = float(close.ewm(span=200, adjust=False).mean().iloc[-1])
    ema50_rising = bool(len(ema50_s) >= 11 and float(ema50_s.iloc[-1]) > float(ema50_s.iloc[-11]))
    stage2 = bool(last_close > ema200 and ema50 > ema200 and ema50_rising)

    # 20-day Institutional Up/Down Volume Ratio
    win20 = df.iloc[-20:]
    up_vol_20 = float(win20.loc[win20["Close"] >= win20["Open"], "Volume"].sum())
    dn_vol_20 = float(win20.loc[win20["Close"] < win20["Open"], "Volume"].sum())
    ud_vol_ratio = round(up_vol_20 / dn_vol_20, 2) if dn_vol_20 > 0 else 2.0

    if not (ema20 > ema50 and last_close >= ema20 * 0.985):
        return None

    # 20D, 2M (42D), 63D, 6M (126D), 1Y (252D) Returns & Relative Strength vs Nifty 500
    ret20 = float((last_close / float(close.iloc[-21]) - 1.0) * 100.0)
    ret42 = float((last_close / float(close.iloc[-43]) - 1.0) * 100.0) if len(close) >= 43 else ret20
    ret63 = float((last_close / float(close.iloc[-64]) - 1.0) * 100.0)
    ret126 = float((last_close / float(close.iloc[-127]) - 1.0) * 100.0) if len(close) >= 127 else ret63
    ret252 = float((last_close / float(close.iloc[-252]) - 1.0) * 100.0) if len(close) >= 252 else ret126
    rs_raw = 0.4 * (ret20 - bench_ret20) + 0.6 * (ret63 - bench_ret63)

    # RS New High (20-session RS line breakout vs benchmark)
    rs_new_high = False
    if bench_series is not None:
        aligned_bench = bench_series.reindex(df.index).ffill()
        rs_line = (close / aligned_bench).dropna()
        if len(rs_line) >= 22:
            rs_new_high = bool(float(rs_line.iloc[-1]) > float(rs_line.iloc[-21:-1].max()))

    # 52-Week High Proximity (up to 252 trading sessions)
    high_52w = float(high.iloc[-min(len(high), 252) :].max())
    pct_off_52w = round(((last_close - high_52w) / high_52w) * 100.0, 2) if high_52w > 0 else 0.0

    # Volatility & VCP Contraction
    atr14 = float(compute_atr(df, 14).iloc[-1])
    atr10 = float(compute_atr(df, 10).iloc[-1])
    atr30 = float(compute_atr(df, 30).iloc[-1])
    if math.isnan(atr14) or atr14 <= 0:
        return None
    vcp_ratio = round(atr10 / atr30, 2) if atr30 and atr30 > 0 else 1.0

    # Volume & Pocket Pivot (up-day volume > max down-day volume of prior 10 sessions)
    last_vol = float(volume.iloc[-1])
    vol_ratio = round(last_vol / avg_vol_20, 2)
    green_candle = last_close >= last_open

    prior_10 = df.iloc[-11:-1]
    down_vols = prior_10.loc[prior_10["Close"] < prior_10["Open"], "Volume"]
    max_down_vol_10 = float(down_vols.max()) if not down_vols.empty else 0.0
    is_pocket_pivot = bool(
        green_candle
        and max_down_vol_10 > 0
        and last_vol > max_down_vol_10
        and (last_low <= ema10 * 1.015 or last_low <= ema20 * 1.015)
    )

    # Consolidation Pivot (20D/50D), Base Duration & Dual Trail Floors
    pivot_20 = float(high.iloc[-21:-1].max())
    pivot_50 = float(high.iloc[-51:-1].max())
    pivot = pivot_20 if (pivot_50 - pivot_20) / pivot_20 > 0.06 else pivot_50
    base_low_10 = float(low.iloc[-10:].min())
    low_5d = float(low.iloc[-5:].min())
    dc20_low = round(float(low.iloc[-20:].min()), 2)
    st_10_3, _st_dir = compute_supertrend_sma(df, period=10, mult=3.0)
    st_10_4, _st_dir4 = compute_supertrend_sma(df, period=10, mult=4.0)

    # Estimate base duration in weeks (consecutive prior sessions trading below pivot * 1.015 & within 25% of pivot)
    prior_closes = close.iloc[:-1].to_numpy(dtype=float)
    base_days = 0
    for c_val in reversed(prior_closes[-120:]):
        if pivot * 0.75 <= c_val <= pivot * 1.015:
            base_days += 1
        else:
            break
    base_weeks = max(1, round(base_days / 5.0))

    dist_from_pivot_pct = ((last_close - pivot) / pivot) * 100.0
    dist_from_ema10_pct = ((last_close - ema10) / ema10) * 100.0
    dist_from_ema20_pct = ((last_close - ema20) / ema20) * 100.0

    return {
        "symbol": symbol,
        "company": company,
        "industry": industry,
        "sector_tag": industry_to_primary_sector(industry),
        "cap_tier": cap_tier,
        "price_band": price_band,
        "close": round(last_close, 2),
        "ema10": round(ema10, 2),
        "ema20": round(ema20, 2),
        "ema50": round(ema50, 2),
        "ema200": round(ema200, 2),
        "stage2": stage2,
        "ud_vol_ratio": ud_vol_ratio,
        "atr14": round(atr14, 2),
        "vcp_ratio": vcp_ratio,
        "turnover_cr": round(turnover_cr, 2),
        "vol_ratio": vol_ratio,
        "green_candle": green_candle,
        "is_pocket_pivot": is_pocket_pivot,
        "high_52w": round(high_52w, 2),
        "pct_off_52w": pct_off_52w,
        "rs_new_high": rs_new_high,
        "ret_20d": round(ret20, 2),
        "ret_2m": round(ret42, 2),
        "ret_63d": round(ret63, 2),
        "ret_6m": round(ret126, 2),
        "ret_1y": round(ret252, 2),
        "rs_raw": rs_raw,
        "pivot": round(pivot, 2),
        "base_low_10": round(base_low_10, 2),
        "low_5d": round(low_5d, 2),
        "st_10_3": st_10_3,
        "st_10_4": st_10_4,
        "dc20_low": dc20_low,
        "base_weeks": base_weeks,
        "dist_from_pivot_pct": round(dist_from_pivot_pct, 2),
        "dist_from_ema10_pct": round(dist_from_ema10_pct, 2),
        "dist_from_ema20_pct": round(dist_from_ema20_pct, 2),
        "ema_stacked": bool(last_close > ema10 > ema20 > ema50),
    }


def classify_and_enrich(
    records: list[dict[str, Any]],
    tradepulse_url: str,
    size_multiplier: float,
    leading_sectors: list[str] | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    if not records:
        return [], [], [], []

    core_recs = [r for r in records if r.get("cap_tier") != "NIFTY MICROCAP 250"]
    micro_recs = [r for r in records if r.get("cap_tier") == "NIFTY MICROCAP 250"]
    core_rs = np.array([r["rs_raw"] for r in core_recs]) if core_recs else np.array([0.0])
    micro_rs = np.array([r["rs_raw"] for r in micro_recs]) if micro_recs else np.array([0.0])
    breakout_ready: list[dict[str, Any]] = []
    ema_pullback: list[dict[str, Any]] = []
    pocket_pivots: list[dict[str, Any]] = []
    extended: list[dict[str, Any]] = []

    for r in records:
        is_micro = r.get("cap_tier") == "NIFTY MICROCAP 250"
        book = "MICROCAP" if is_micro else "CORE"
        rs_pool = micro_rs if is_micro else core_rs
        rs_rank = round(float((rs_pool <= r["rs_raw"]).mean() * 100.0), 1)
        r["rs_rank"] = rs_rank

        close = r["close"]
        atr14 = r["atr14"]
        pivot = r["pivot"]
        ema10 = r["ema10"]
        ema20 = r["ema20"]

        setup_type: str | None = None
        strategies: list[str] = []
        buy_low = buy_high = initial_stop = 0.0
        trigger_note = ""

        is_ext = r["dist_from_ema20_pct"] > 8.0 and rs_rank >= PULLBACK_RS_MIN and r["ema_stacked"]
        is_bo = (
            not is_ext
            and rs_rank >= BREAKOUT_RS_MIN
            and r["ema10"] > r["ema20"] > r["ema50"]
            and -3.5 <= r["dist_from_pivot_pct"] <= 2.5
        )
        is_pb = (
            not is_ext
            and rs_rank >= PULLBACK_RS_MIN
            and r["ema10"] > r["ema20"] > r["ema50"]
            and (abs(r["dist_from_ema10_pct"]) <= 2.0 or abs(r["dist_from_ema20_pct"]) <= 2.0)
            and (r["vol_ratio"] <= 0.95 or r["green_candle"])
        )
        is_pp = (
            not is_ext
            and rs_rank >= BREAKOUT_RS_MIN
            and r["ema10"] > r["ema20"] > r["ema50"]
            and r["is_pocket_pivot"]
            and close <= pivot * 1.025
        )
        is_darvas = is_bo and r["pct_off_52w"] >= -10.0 and r["vcp_ratio"] <= 0.85

        if is_ext:
            setup_type = "Extended"
            strategies = ["Extended"]
            trigger_note = f"Extended +{r['dist_from_ema20_pct']}% above 20-EMA; wait for pullback"
        elif is_bo:
            setup_type = "Darvas / 52W" if is_darvas and r["pct_off_52w"] >= -5.0 else "Breakout Ready"
            strategies.append("Breakout Ready")
            if is_darvas:
                strategies.append("Darvas / 52W")
            if is_pp:
                strategies.append("Pocket Pivot")
            buy_low = round(pivot, 2)
            buy_high = round(pivot * 1.025, 2)
            initial_stop = round(max(r["base_low_10"], pivot - 1.5 * atr14), 2)
            rs_tag = " • RS New High" if r["rs_new_high"] else ""
            if r["dist_from_pivot_pct"] >= 0 and r["vol_ratio"] >= 1.5:
                trigger_note = f"Breaking out above ₹{pivot} on {r['vol_ratio']}x vol{rs_tag}"
            elif r["vcp_ratio"] <= 0.85:
                trigger_note = f"Tight VCP ({r['vcp_ratio']}); watch close > ₹{pivot}{rs_tag}"
            else:
                trigger_note = f"Near ₹{pivot} pivot ({r['pct_off_52w']}% off 52W H){rs_tag}"
        elif is_pp:
            setup_type = "Pocket Pivot"
            strategies.append("Pocket Pivot")
            if is_pb:
                strategies.append("EMA Pullback")
            buy_low = round(min(ema10, close) * 0.995, 2)
            buy_high = round(min(pivot * 1.025, close * 1.02), 2)
            initial_stop = round(min(r["low_5d"], ema20 - 0.75 * atr14), 2)
            rs_tag = " • RS New High" if r["rs_new_high"] else ""
            trigger_note = f"Pocket Pivot inside base ({r['vol_ratio']}x vol); main pivot ₹{pivot}{rs_tag}"
        elif is_pb:
            setup_type = "EMA Pullback"
            strategies.append("EMA Pullback")
            anchor = ema10 if abs(r["dist_from_ema10_pct"]) <= abs(r["dist_from_ema20_pct"]) else ema20
            anchor_label = "10-EMA" if anchor == ema10 else "20-EMA"
            buy_low = round(min(anchor, close) * 0.995, 2)
            buy_high = round(max(anchor, close) * 1.015, 2)
            initial_stop = round(min(r["low_5d"], ema20 - 0.75 * atr14), 2)
            rs_tag = " • RS New High" if r["rs_new_high"] else ""
            trigger_note = f"Low-risk pullback to rising {anchor_label} (vol {r['vol_ratio']}x){rs_tag}"

        if not setup_type:
            continue

        if setup_type != "Extended" and (rs_rank >= 85.0 or r["rs_new_high"]):
            if "RS Leader" not in strategies:
                strategies.append("RS Leader")

        item: dict[str, Any] = {
            "symbol": r["symbol"],
            "company": r["company"],
            "industry": r["industry"],
            "sector_tag": r["sector_tag"],
            "cap_tier": r["cap_tier"],
            "price_band": r.get("price_band", "N/A"),
            "setup_type": setup_type,
            "strategies": strategies,
            "close": close,
            "rs_rank": rs_rank,
            "rs_new_high": r["rs_new_high"],
            "high_52w": r["high_52w"],
            "pct_off_52w": r["pct_off_52w"],
            "ret_20d": r["ret_20d"],
            "ret_2m": r["ret_2m"],
            "ret_63d": r["ret_63d"],
            "ret_6m": r["ret_6m"],
            "ret_1y": r["ret_1y"],
            "book": book,
            "st_10_3": r["st_10_3"],
            "st_10_4": r["st_10_4"],
            "dc20_low": r["dc20_low"],
            "trail_rule": "SuperTrend(10, 4.0) Close" if is_micro else "Dual Trail (ST 10/3 + 20D Low)",
            "base_weeks": r["base_weeks"],
            "dist_from_pivot_pct": r["dist_from_pivot_pct"],
            "dist_from_ema20_pct": r["dist_from_ema20_pct"],
            "turnover_cr": r["turnover_cr"],
            "vol_ratio": r["vol_ratio"],
            "vcp_ratio": r["vcp_ratio"],
            "ema10": ema10,
            "ema20": ema20,
            "ema50": r["ema50"],
            "ema200": r["ema200"],
            "stage2": r["stage2"],
            "ud_vol_ratio": r["ud_vol_ratio"],
            "trigger_note": trigger_note,
            "tradingview_url": f"https://www.tradingview.com/chart/?symbol=NSE:{r['symbol']}",
            "screener_url": f"https://www.screener.in/company/{r['symbol']}/consolidated/",
        }

        if setup_type != "Extended":
            entry_ref = buy_low if setup_type in {"Breakout Ready", "Darvas / 52W"} else close
            if is_micro:
                raw_initial_stop = round(min(r["base_low_10"], close - 2.0 * atr14), 2)
                nat_risk_pct = round(((entry_ref - raw_initial_stop) / entry_ref) * 100.0, 2)
                if nat_risk_pct <= 0.5 or nat_risk_pct > 15.0:
                    continue
                # Microcap Alpha #2 rule: Adaptive 8.0% - 12.0% stop band
                risk_pct = round(min(12.0, max(8.0, nat_risk_pct)), 2)
            else:
                raw_initial_stop = initial_stop
                nat_risk_pct = round(((entry_ref - raw_initial_stop) / entry_ref) * 100.0, 2)
                if nat_risk_pct <= 0.5 or nat_risk_pct > MAX_RISK_PCT:
                    continue
                # Core Champion v5 rule: Adaptive 4.0% - 6.0% stop band
                risk_pct = round(min(6.0, max(4.0, nat_risk_pct)), 2)
            initial_stop = round(entry_ref * (1.0 - risk_pct / 100.0), 2)
            risk_per_share = max(entry_ref - initial_stop, 0.01)
            be_trigger_2r = round(entry_ref + 2.0 * risk_per_share, 2)

            item.update(
                {
                    "buy_zone": [buy_low, buy_high],
                    "entry_ref": round(entry_ref, 2),
                    "initial_stop": initial_stop,
                    "raw_initial_stop": raw_initial_stop,
                    "stop_clamped": bool(abs(risk_pct - nat_risk_pct) >= 0.05),
                    "risk_pct": risk_pct,
                    "be_trigger_2r": be_trigger_2r,
                    "target_2r": be_trigger_2r,
                    "target_3r": round(entry_ref + 3.0 * risk_per_share, 2),
                    "size_multiplier": size_multiplier,
                    "volume_confirmed": bool(r["vol_ratio"] >= 1.5 or r["is_pocket_pivot"]),
                    "tradepulse_url": (
                        f"{tradepulse_url.rstrip('/')}/?"
                        + urlencode(
                            {
                                "symbol": r["symbol"],
                                "entry": round(entry_ref, 2),
                                "stop": initial_stop,
                                "sector": r["industry"],
                                "setup": setup_type,
                            }
                        )
                    ),
                }
            )

            score, grade = compute_top_trader_score(item, leading_sectors or [])
            item["setup_score"] = score
            item["setup_grade"] = grade

            if setup_type in {"Breakout Ready", "Darvas / 52W"}:
                breakout_ready.append(item)
            elif setup_type == "Pocket Pivot":
                pocket_pivots.append(item)
            else:
                ema_pullback.append(item)
        else:
            item["setup_score"] = 45
            item["setup_grade"] = "WAIT"
            extended.append(item)

    rank_key = lambda x: (x["setup_score"], x["rs_rank"], x["rs_new_high"], -x["vcp_ratio"])
    breakout_ready.sort(key=rank_key, reverse=True)
    pocket_pivots.sort(key=rank_key, reverse=True)
    ema_pullback.sort(key=rank_key, reverse=True)
    extended.sort(key=lambda x: x["rs_rank"], reverse=True)

    # No artificial cap: return every qualifying setup ranked by Top-Trader Score
    return breakout_ready, ema_pullback, pocket_pivots, extended


def send_telegram_summary(payload: dict[str, Any]) -> None:
    token = os.getenv("TELEGRAM_BOT_TOKEN")
    chat_id = os.getenv("TELEGRAM_CHAT_ID")
    if not token or not chat_id:
        return

    regime = payload["market_regime"]["status"]
    sectors = ", ".join(payload["leading_sectors"][:5]) or "All Sectors"
    lines = [
        f"NSE Stock Scanner ({payload['scan_date_ist']})",
        f"Regime: {regime} | Sectors: {sectors}",
        "",
    ]

    if regime == "RED":
        lines.append("Regime is RED — Watchlist only (no fresh breakouts).")

    def fmt_row(s: dict[str, Any]) -> str:
        rs_star = "★" if s.get("rs_new_high") else ""
        return (
            f"• [{s.get('setup_grade', 'A')} {s.get('setup_score', 0)}] {s['symbol']} ({s.get('cap_tier', '').replace('NIFTY ', '')}) "
            f"(RS {s['rs_rank']}{rs_star}, 6M {s.get('ret_6m', s['ret_63d']):+.0f}%) "
            f"| Buy ₹{s['buy_zone'][0]}–{s['buy_zone'][1]} | SL ₹{s['initial_stop']} ({s['risk_pct']}%) | BE ₹{s['be_trigger_2r']}"
        )

    actionable = [s for s in payload.get("setups", []) if s.get("setup_type") != "Extended"]
    core_aplus = [s for s in actionable if s.get("setup_grade") == "A+" and s.get("book", "CORE") == "CORE"]
    micro_aplus = [s for s in actionable if s.get("setup_grade") == "A+" and s.get("book") == "MICROCAP"]
    if core_aplus:
        shown_c = core_aplus[:10]
        lines.append(f"Core Champion A+ ({len(shown_c)} of {len(core_aplus)} | 4-6% SL):")
        lines.extend(fmt_row(s) for s in shown_c)
    if micro_aplus:
        if core_aplus:
            lines.append("")
        shown_m = micro_aplus[:5]
        lines.append(f"Microcap Alpha A+ ({len(shown_m)} of {len(micro_aplus)} | 8-12% SL, ST 10/4):")
        lines.extend(fmt_row(s) for s in shown_m)
    if not core_aplus and not micro_aplus:
        lines.append(f"No Champion A+ setups today ({len(actionable)} Grade A/B setups on web).")

    text = "\n".join(lines)
    if len(text) > 3950:
        text = text[:3920].rsplit("\n", 1)[0] + "\n... (truncated — view all on NSE Setup Finder)"

    try:
        requests.post(
            f"https://api.telegram.org/bot{token}/sendMessage",
            json={"chat_id": chat_id, "text": text},
            timeout=15,
        )
    except Exception as exc:
        print(f"[WARN] Telegram alert failed: {exc}")


def main() -> int:
    parser = argparse.ArgumentParser(description="NSE Midcap 150 & Smallcap 250 Setup Scanner Pro")
    parser.add_argument("--tracker-dir", type=Path, default=None, help="Local path to nse-tracker repo")
    parser.add_argument("--tracker-url", type=str, default=DEFAULT_TRACKER_URL, help="Live nse-tracker Pages URL")
    parser.add_argument("--tradepulse-url", type=str, default=DEFAULT_TRADEPULSE_URL, help="Live TradePulse Pages URL")
    parser.add_argument("--universe-cache", type=Path, default=Path("data/universe.csv"), help="Cached NSE universe CSV")
    parser.add_argument("--output", type=Path, default=Path("setups.json"), help="Output JSON path")
    parser.add_argument("--sectors", type=str, default="", help="Comma-separated sector override")
    parser.add_argument("--all-sectors", action="store_true", help="Ignore sector filter and scan full 400-stock universe")
    parser.add_argument("--refresh-universe", action="store_true", help="Force re-download of NSE constituent CSVs")
    args = parser.parse_args()

    now_ist = datetime.now(IST)
    print(f"[INFO] Starting NSE Stock Scanner Pro at {now_ist.strftime('%Y-%m-%d %H:%M IST')}")

    sector_override = [s for s in args.sectors.split(",") if s.strip()] if args.sectors else None
    tracker_ctx = extract_tracker_context(args.tracker_dir, args.tracker_url, sector_override)
    leading_sectors = tracker_ctx["leading_sectors"]

    print(f"[INFO] Regime: {tracker_ctx['regime']} | Leading Sectors: {leading_sectors or 'ALL'} | All-Sectors Scan: {args.all_sectors}")

    universe = load_universe(args.universe_cache, refresh=args.refresh_universe)
    if leading_sectors and not args.all_sectors:
        filtered = universe[universe["Industry"].apply(lambda ind: industry_matches_leading_sectors(ind, leading_sectors))]
        if len(filtered) >= 15:
            universe = filtered
        else:
            print(f"[WARN] Sector filter matched only {len(filtered)} stocks; scanning full universe.")

    price_bands = fetch_nse_price_bands()
    band_map: dict[str, str] = {}
    excluded_low_band = 0
    if price_bands:
        keep_mask = []
        for sym in universe["Symbol"].tolist():
            ok, b_str = is_eligible_circuit_band(sym, price_bands)
            band_map[sym] = b_str
            keep_mask.append(ok)
            if not ok:
                excluded_low_band += 1
        universe = universe[keep_mask].reset_index(drop=True)
        print(f"[INFO] Excluded {excluded_low_band} stocks with <{int(MIN_CIRCUIT_BAND_PCT)}% circuit band / T2T series.")

    print(f"[INFO] Scanning {len(universe)} stocks (Next 50 / Midcap 150 / Smallcap 250 / Microcap 250)...")
    bench_series, bench_ret20, bench_ret63 = fetch_benchmark_series()

    yf_tickers = [f"{sym}.NS" for sym in universe["Symbol"].tolist()]
    ohlcv_map = download_ohlcv_batch(yf_tickers, period="18mo")

    analyzed: list[dict[str, Any]] = []
    for row in universe.itertuples(index=False):
        yf_sym = f"{row.Symbol}.NS"
        df = ohlcv_map.get(yf_sym)
        if df is None:
            continue
        if not price_bands and has_low_circuit_locks(df):
            continue
        metrics = analyze_stock(
            symbol=row.Symbol,
            company=getattr(row, "_1", row.Symbol),
            industry=row.Industry,
            cap_tier=row.CapTier,
            df=df,
            bench_series=bench_series,
            bench_ret20=bench_ret20,
            bench_ret63=bench_ret63,
            price_band=band_map.get(row.Symbol, "N/A"),
        )
        if metrics:
            analyzed.append(metrics)

    breakout_ready, ema_pullback, pocket_pivots, extended = classify_and_enrich(
        analyzed,
        tradepulse_url=args.tradepulse_url,
        size_multiplier=tracker_ctx["size_multiplier"],
        leading_sectors=leading_sectors,
    )

    actionable = sorted(
        breakout_ready + pocket_pivots + ema_pullback,
        key=lambda x: (x["setup_score"], x["rs_rank"], x["rs_new_high"]),
        reverse=True,
    )
    unified_setups = actionable + extended

    payload = {
        "generated_at_ist": now_ist.isoformat(timespec="seconds"),
        "scan_date_ist": now_ist.strftime("%Y-%m-%d"),
        "market_regime": {
            "status": tracker_ctx["regime"],
            "score": tracker_ctx["regime_score"],
            "size_multiplier": tracker_ctx["size_multiplier"],
            "action_mode": (
                "FULL_SIZE"
                if tracker_ctx["regime"] == "GREEN"
                else ("HALF_SIZE" if tracker_ctx["regime"] == "YELLOW" else "WATCHLIST_ONLY")
            ),
        },
        "leading_sectors": leading_sectors,
        "summary": {
            "universe_scanned": int(len(universe)),
            "uptrend_qualified": len(analyzed),
            "breakout_ready_count": len(breakout_ready),
            "pocket_pivot_count": len(pocket_pivots),
            "ema_pullback_count": len(ema_pullback),
            "extended_count": len(extended),
        },
        "setups": unified_setups,
        "breakout_ready": breakout_ready,
        "pocket_pivots": pocket_pivots,
        "ema_pullback": ema_pullback,
        "extended_watchlist": extended,
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(
        f"[DONE] Saved {args.output}: "
        f"{len(breakout_ready)} Breakout/Darvas, {len(pocket_pivots)} Pocket Pivot, "
        f"{len(ema_pullback)} EMA Pullback, {len(extended)} Extended."
    )

    send_telegram_summary(payload)
    return 0


if __name__ == "__main__":
    sys.exit(main())
