#!/usr/bin/env python3
"""
NSE Midcap 150 & Smallcap 250 Stock Scanner & Buy-Zone Engine (Pro)
Bridges the NSE Sector Rotation Tracker (nse-tracker), NSE Setup Finder, and TradePulse.

Computes:
  - EMA Stack (10/20/50), 3M/6M/12M Relative Strength rank, and RS New High (20D)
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
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta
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
NSE_EQUITY_LIST_URL = "https://nsearchives.nseindia.com/content/equities/EQUITY_L.csv"
MIN_CIRCUIT_BAND_PCT = float(os.getenv("MIN_CIRCUIT_BAND_PCT", "10.0"))
IPO_LOOKBACK_DAYS = int(os.getenv("IPO_LOOKBACK_DAYS", "540"))  # ~18 months for recent IPO feed & lock-in tagging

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
    "IPO / Recent Listing": ["NIFTY IPO", "IPO"],
}

MIN_TURNOVER_CR = float(os.getenv("MIN_TURNOVER_CR", "5.0"))
MIN_PRICE = float(os.getenv("MIN_PRICE", "50.0"))
BREAKOUT_RS_MIN = float(os.getenv("BREAKOUT_RS_MIN", "70.0"))
PULLBACK_RS_MIN = float(os.getenv("PULLBACK_RS_MIN", "75.0"))
# Extra symbols to price in the Holdings Exit Monitor (e.g. stocks that left the index). Comma-separated.
EXTRA_SYMBOLS = [x.strip().upper() for x in os.getenv("EXTRA_SYMBOLS", "").split(",") if x.strip()]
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



def fetch_nse_surveillance() -> tuple[dict[str, str], set[str]]:
    """
    Fetch live NSE ASM (Long-Term & Short-Term) and GSM surveillance lists via session cookies.
    Returns (asm_map: {SYMBOL: surv_code}, gsm_set: {SYMBOL, ...}). Graceful fallback on timeout/block.
    """
    asm_map: dict[str, str] = {}
    gsm_set: set[str] = set()
    try:
        sess = requests.Session()
        hdrs = {
            **HTTP_HEADERS,
            "Accept": "application/json,text/plain,*/*",
            "Referer": "https://www.nseindia.com/reports/asm",
        }
        sess.get("https://www.nseindia.com", headers=hdrs, timeout=10)

        r_asm = sess.get("https://www.nseindia.com/api/reportASM", headers=hdrs, timeout=12)
        if r_asm.ok:
            data = r_asm.json() or {}
            for bucket in ("longterm", "shortterm"):
                rows = data.get(bucket, {}).get("data", []) if isinstance(data.get(bucket), dict) else []
                for row in rows:
                    sym = str(row.get("symbol", "")).strip().upper()
                    code = str(row.get("survCode") or row.get("asmSurvIndicator") or bucket.upper()).strip()
                    if sym:
                        asm_map[sym] = code

        r_gsm = sess.get("https://www.nseindia.com/api/reportGSM", headers=hdrs, timeout=12)
        if r_gsm.ok:
            rows = r_gsm.json() or []
            if isinstance(rows, list):
                for row in rows:
                    sym = str(row.get("symbol", "")).strip().upper()
                    if sym:
                        gsm_set.add(sym)

        print(f"[INFO] Loaded NSE surveillance: {len(asm_map)} ASM stocks, {len(gsm_set)} GSM stocks.")
    except Exception as exc:
        print(f"[WARN] Could not fetch NSE ASM/GSM surveillance lists: {exc}")
    return asm_map, gsm_set


def fetch_nse_equity_listings() -> dict[str, dict[str, Any]]:
    """
    Fetch official NSE EQUITY_L.csv returning {SYMBOL: {"company": str, "series": str, "listing_date": date}}.
    Used to (1) include recent mainboard IPOs (last ~18 months) in the scanner universe, and
    (2) attach SEBI 6-month pre-IPO lock-in expiry dates to all recently listed stocks.
    """
    try:
        resp = requests.get(NSE_EQUITY_LIST_URL, headers=HTTP_HEADERS, timeout=25)
        if resp.ok and "DATE OF LISTING" in resp.text.upper():
            df = pd.read_csv(io.StringIO(resp.text))
            df.columns = [str(c).strip().upper() for c in df.columns]
            listings: dict[str, dict[str, Any]] = {}
            for row in df.itertuples(index=False):
                sym = str(getattr(row, "SYMBOL", "")).strip().upper()
                if not sym or "DUMMY" in sym or " " in sym:
                    continue
                ser = str(getattr(row, "SERIES", "")).strip().upper()
                comp = str(getattr(row, "_1", sym)).strip()
                raw_dt = str(getattr(row, "_3", "")).strip()
                parsed = pd.to_datetime(raw_dt, format="%d-%b-%Y", errors="coerce")
                if pd.isna(parsed):
                    parsed = pd.to_datetime(raw_dt, errors="coerce")
                if pd.isna(parsed):
                    continue
                if sym not in listings or ser == "EQ":
                    listings[sym] = {
                        "company": comp,
                        "series": ser,
                        "listing_date": parsed.date(),
                    }
            print(f"[INFO] Loaded official NSE listing dates for {len(listings)} mainboard equities.")
            return listings
    except Exception as exc:
        print(f"[WARN] Could not fetch NSE EQUITY_L.csv listing dates: {exc}")
    return {}


def _nse_csv(url: str) -> pd.DataFrame | None:
    """One NSE archive CSV, or None if it is not published yet / blocked. Never raises."""
    try:
        resp = requests.get(url, headers=HTTP_HEADERS, timeout=25)
        if resp.ok and "," in resp.text[:400] and "<html" not in resp.text[:400].lower():
            df = pd.read_csv(io.StringIO(resp.text), skipinitialspace=True)
            df.columns = [str(c).strip() for c in df.columns]
            return df
        print(f"[WARN] NSE file not available ({resp.status_code}): {url.rsplit('/', 1)[-1]}")
    except Exception as exc:
        print(f"[WARN] NSE file failed: {url.rsplit('/', 1)[-1]}: {exc}")
    return None


def fetch_nse_index_close(day: Any, name: str = "Nifty 500") -> float | None:
    """Official closing value of one index for one day (ind_close_all file, published in the evening)."""
    df = _nse_csv(f"https://nsearchives.nseindia.com/content/indices/ind_close_all_{day:%d%m%Y}.csv")
    if df is None or not {"Index Name", "Closing Index Value"}.issubset(df.columns):
        return None
    row = df[df["Index Name"].astype(str).str.strip().str.upper() == name.upper()]
    if row.empty:
        return None
    if "Index Date" in df.columns:
        stamp = pd.to_datetime(str(row["Index Date"].iloc[0]).strip(), format="%d-%m-%Y", errors="coerce")
        if pd.notna(stamp) and stamp.date() != day:
            return None
    value = pd.to_numeric(row["Closing Index Value"], errors="coerce").iloc[0]
    return float(value) if pd.notna(value) and value > 0 else None


def complete_benchmark_from_nse(bench: pd.Series | None, last_day: Any) -> tuple[pd.Series | None, str]:
    """
    Yahoo often publishes the Nifty 500 close later than stock prices. Fill the missing days (up to 5) from NSE,
    and prefer NSE's value for the latest day. Returns (series, source label). A value more than 12% away from
    the previous close is refused, so a wrong file cannot move the market gate.
    """
    if bench is None or last_day is None:
        return bench, "YAHOO"
    out = bench.dropna().copy()
    if out.empty:
        return bench, "YAHOO"
    days = [d.date() for d in pd.bdate_range(out.index[-1].date() + timedelta(days=1), last_day)]
    if len(days) > 5:
        return out, "YAHOO"
    source = "YAHOO"
    for day in days or [last_day]:
        value = fetch_nse_index_close(day)
        if value is None:
            continue
        stamp = pd.Timestamp(day)
        earlier = out[out.index < stamp]
        if earlier.empty or abs(value / float(earlier.iloc[-1]) - 1.0) > 0.12:
            print(f"[WARN] Refused NSE Nifty 500 value {value} for {day}: too far from the previous close.")
            continue
        out.loc[stamp] = value
        source = "NSE"
    return out.sort_index(), source


def fetch_nse_result_dates(today: Any, days_ahead: int = 45) -> dict[str, str] | None:
    """{SYMBOL: next results date} from NSE board-meeting notices. None = could not load (so the date is unknown)."""
    hdrs = {**HTTP_HEADERS, "Accept": "application/json,text/plain,*/*",
            "Referer": "https://www.nseindia.com/companies-listing/corporate-filings-board-meetings"}
    params = {"index": "equities", "from_date": f"{today:%d-%m-%Y}", "to_date": f"{today + timedelta(days=days_ahead):%d-%m-%Y}"}
    for host in ("https://www.nseindia.com", "https://www.nseindia.in"):
        try:
            sess = requests.Session()
            sess.get(host, headers=hdrs, timeout=10)
            resp = sess.get(f"{host}/api/corporate-board-meetings", params=params, headers=hdrs, timeout=20)
            rows = resp.json() if resp.ok else None
            if isinstance(rows, dict):
                rows = rows.get("data")
            if not isinstance(rows, list) or not rows:
                continue
            found: dict[str, str] = {}
            for row in rows:
                text = f"{row.get('bm_purpose', '')} {row.get('bm_desc', '')}".lower()
                day = pd.to_datetime(str(row.get("bm_date", "")).strip(), format="%d-%b-%Y", errors="coerce")
                sym = str(row.get("bm_symbol", "")).strip().upper()
                if not sym or pd.isna(day) or day.date() < today or "result" not in text:
                    continue
                iso = day.date().isoformat()
                if sym not in found or iso < found[sym]:
                    found[sym] = iso
            print(f"[INFO] NSE results calendar: {len(found)} companies in the next {days_ahead} days.")
            return found
        except Exception as exc:
            print(f"[WARN] NSE results calendar failed on {host}: {exc}")
    return None


def check_prices_with_nse(ohlcv_map: dict[str, pd.DataFrame], day: Any) -> dict[str, Any] | None:
    """Compare Yahoo closes with NSE's daily file for the same day. None = file not available."""
    if day is None:
        return None
    df = _nse_csv(f"https://nsearchives.nseindia.com/products/content/sec_bhavdata_full_{day:%d%m%Y}.csv")
    if df is None or not {"SYMBOL", "SERIES", "CLOSE_PRICE"}.issubset(df.columns):
        return None
    if "DATE1" in df.columns:
        stamp = pd.to_datetime(str(df["DATE1"].iloc[0]).strip(), format="%d-%b-%Y", errors="coerce")
        if pd.notna(stamp) and stamp.date() != day:
            return None
    df = df[df["SERIES"].astype(str).str.strip().isin(["EQ", "BE", "BZ"])]
    nse = dict(zip(df["SYMBOL"].astype(str).str.strip().str.upper(), pd.to_numeric(df["CLOSE_PRICE"], errors="coerce")))
    compared, wrong = 0, {}
    for key, frame in ohlcv_map.items():
        sym = key.replace(".NS", "")
        official = nse.get(sym)
        if frame is None or frame.empty or official is None or not official > 0 or pd.Timestamp(frame.index[-1]).date() != day:
            continue
        compared += 1
        ours = float(frame["Close"].iloc[-1])
        if abs(ours / official - 1.0) > 0.01:
            wrong[sym] = {"yahoo": round(ours, 2), "nse": round(float(official), 2)}
    print(f"[INFO] NSE price check: {compared} compared, {len(wrong)} differ by more than 1%.")
    return {"compared": compared, "mismatched": len(wrong), "symbols": wrong}


def compute_ipo_lockin_info(
    symbol: str,
    df: pd.DataFrame,
    equity_listings: dict[str, dict[str, Any]],
    ref_date: Any,
) -> dict[str, Any]:
    """
    Compute SEBI 6-month pre-IPO non-promoter lock-in expiry (~180 calendar days from listing date)
    for any stock listed within IPO_LOOKBACK_DAYS (default 540 days / ~18 months).
    """
    listing_dt = None
    info = equity_listings.get(symbol)
    if info and info.get("listing_date") is not None:
        listing_dt = info["listing_date"]
    elif df is not None and not df.empty and len(df) < 320:
        # Fallback when EQUITY_L.csv is unavailable: first trading bar in 18mo OHLCV
        first_idx = df.index[0]
        listing_dt = first_idx.date() if hasattr(first_idx, "date") else None

    if listing_dt is None:
        return {
            "is_ipo": False,
            "listing_date": None,
            "ipo_lockin_6m_date": None,
            "ipo_lockin_days_left": None,
            "ipo_lockin_status": None,
            "ipo_lockin_note": "",
        }

    ref_d = ref_date.date() if hasattr(ref_date, "date") else ref_date
    age_days = (ref_d - listing_dt).days
    if age_days < 0 or age_days > IPO_LOOKBACK_DAYS:
        return {
            "is_ipo": False,
            "listing_date": listing_dt.strftime("%Y-%m-%d"),
            "ipo_lockin_6m_date": None,
            "ipo_lockin_days_left": None,
            "ipo_lockin_status": None,
            "ipo_lockin_note": "",
        }

    lockin_dt = listing_dt + timedelta(days=180)
    days_left = (lockin_dt - ref_d).days
    lockin_disp = lockin_dt.strftime("%d %b %Y")

    if -7 <= days_left <= 21:
        status = "ALERT"
        when_str = f"in {days_left}d" if days_left > 0 else ("today" if days_left == 0 else f"{abs(days_left)}d ago")
        note = f"6M Lock-in: ~{lockin_disp} ({when_str}) — Supply risk"
    elif days_left > 21:
        status = "UPCOMING"
        note = f"6M Lock-in: ~{lockin_disp} (in {days_left}d)"
    else:
        status = "PASSED"
        note = f"6M Lock-in Passed (~{lockin_disp})"

    return {
        "is_ipo": True,
        "listing_date": listing_dt.strftime("%Y-%m-%d"),
        "ipo_lockin_6m_date": lockin_dt.strftime("%Y-%m-%d"),
        "ipo_lockin_days_left": int(days_left),
        "ipo_lockin_status": status,
        "ipo_lockin_note": note,
    }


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


def compute_lc_gap_risk(
    df: pd.DataFrame,
    price_band: str,
    adr_20_pct: float,
    turnover_cr: float,
    cap_tier: str,
) -> dict[str, Any]:
    """
    Tag Lower-Circuit / Gap-Through Stop-Loss risk as a warning badge (NEVER drops stocks).
    Returns {"lc_risk_level": "HIGH" | "WATCH" | "LOW", "lc_risk_note": str, "lc_gap_hits_60d": int}.
    """
    band_clean = str(price_band or "N/A").strip().lower()
    is_no_band = band_clean == "no band"
    is_10_band = band_clean in {"10%", "10"}
    is_20_band = band_clean in {"20%", "20"}
    is_micro = str(cap_tier or "").upper() == "NIFTY MICROCAP 250"

    # Count sharp downside shocks (close-to-close <= -8.5% or overnight gap-down <= -5.0%) in last 60 sessions
    gap_hits = 0
    if df is not None and len(df) >= 10:
        win = df.iloc[-60:].copy()
        prev_c = win["Close"].shift(1)
        day_ret = ((win["Close"] - prev_c) / prev_c) * 100.0
        gap_down = ((win["Open"] - prev_c) / prev_c) * 100.0
        shock_mask = (day_ret <= -8.5) | (gap_down <= -5.0)
        gap_hits = int(shock_mask.fillna(False).sum())

    if is_no_band:
        return {"lc_risk_level": "LOW", "lc_risk_note": "", "lc_gap_hits_60d": gap_hits}

    reasons: list[str] = []
    if is_10_band:
        reasons.append("10% band")
    if adr_20_pct >= 5.5:
        reasons.append(f"High ADR {adr_20_pct:.1f}%")
    if turnover_cr < 35.0:
        reasons.append(f"Thin liq ₹{turnover_cr:.0f}Cr")
    if is_micro:
        reasons.append("Microcap")
    if gap_hits >= 1:
        reasons.append(f"{gap_hits} sharp gap/drop{'s' if gap_hits > 1 else ''} (60d)")

    # HIGH risk: 10% band + any volatility/liquidity/shock amplifier, OR 20% band with very thin liq + high ADR, OR >=2 shocks
    if (
        (is_10_band and (adr_20_pct >= 5.5 or turnover_cr < 30.0 or is_micro or gap_hits >= 1))
        or (is_20_band and turnover_cr < 15.0 and adr_20_pct >= 6.0)
        or (gap_hits >= 2)
    ):
        note = " + ".join(reasons[:3]) if reasons else "Elevated gap/LC risk"
        return {
            "lc_risk_level": "HIGH",
            "lc_risk_note": f"{note} — Gap-through SL risk",
            "lc_gap_hits_60d": gap_hits,
        }

    # WATCH risk: 10% band (even with ok liquidity), or 20% band with thin liquidity / high ADR / microcap / 1 recent shock
    if (
        is_10_band
        or (is_20_band and (turnover_cr < 35.0 or adr_20_pct >= 6.5 or is_micro or gap_hits >= 1))
    ):
        note = " + ".join(reasons[:3]) if reasons else "Watch gap/LC risk"
        return {
            "lc_risk_level": "WATCH",
            "lc_risk_note": note,
            "lc_gap_hits_60d": gap_hits,
        }

    return {"lc_risk_level": "LOW", "lc_risk_note": "", "lc_gap_hits_60d": gap_hits}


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


def _norm_sector_token(s: str) -> str:
    s_up = str(s or "").strip().upper()
    if s_up.startswith("NIFTY "):
        s_up = s_up[6:].strip()
    return s_up


def industry_matches_leading_sectors(industry: str, leading_sectors: list[str]) -> bool:
    if not leading_sectors:
        return True
    mapped_tags = INDUSTRY_TO_SECTOR_MAP.get(industry, [industry.upper()])
    norm_tags = {_norm_sector_token(t) for t in mapped_tags if t}
    norm_tags.add(_norm_sector_token(industry))
    for sector in leading_sectors:
        s_norm = _norm_sector_token(sector)
        if not s_norm:
            continue
        if s_norm in norm_tags:
            return True
        # Allow whole-word match only for multi-word tags (prevents "IT" matching "CAPITAL GOODS")
        for nt in norm_tags:
            if len(s_norm) >= 3 and s_norm in nt.split():
                return True
            if len(nt) >= 3 and nt in s_norm.split():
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
    in_lead = bool(leading_sectors) and industry_matches_leading_sectors(
        str(item.get("industry", "")), leading_sectors or []
    )
    sec_pts = 10.0 if in_lead else 3.0

    total = int(round(min(100.0, rs_pts + trend_pts + vol_pts + struct_pts + sec_pts)))
    is_micro = str(item.get("book", "CORE")).upper() == "MICROCAP"
    is_aplus = total >= (78 if is_micro else 82) and rs_rank >= (85.0 if is_micro else 88.0) and bool(item.get("stage2"))
    grade = "A+" if is_aplus else ("A" if total >= 68 else "B")
    return total, grade


def fetch_actionable_fundamentals(symbols: list[str], max_workers: int = 8) -> dict[str, dict[str, float | None]]:
    """Fetch quarterly EPS/Rev growth & ROE via yfinance ONLY for actionable setups (fast, graceful fallback)."""
    out: dict[str, dict[str, float | None]] = {}
    if not symbols:
        return out

    today_d = datetime.now(IST).date()

    def _one(sym: str) -> tuple[str, dict[str, Any]]:
        try:
            tk = yf.Ticker(f"{sym}.NS")
            info = tk.info or {}
            eqg = info.get("earningsQuarterlyGrowth")
            rvg = info.get("revenueGrowth")
            roe = info.get("returnOnEquity")
            inst = info.get("heldPercentInstitutions")

            earn_date_str = None
            earn_days_left = None
            earn_soon = False
            try:
                cal = tk.calendar
                ed_list = cal.get("Earnings Date", []) if isinstance(cal, dict) else []
                if ed_list:
                    ed0 = ed_list[0]
                    ed_d = ed0.date() if hasattr(ed0, "date") else ed0
                    d_left = (ed_d - today_d).days
                    if d_left >= 0:
                        earn_date_str = ed_d.strftime("%Y-%m-%d")
                        earn_days_left = int(d_left)
                        earn_soon = d_left <= 7  # ~5 trading days
            except Exception:
                pass

            return sym, {
                "eps_growth_yoy": round(float(eqg) * 100.0, 1) if isinstance(eqg, (int, float)) and not math.isnan(eqg) else None,
                "rev_growth_yoy": round(float(rvg) * 100.0, 1) if isinstance(rvg, (int, float)) and not math.isnan(rvg) else None,
                "roe_pct": round(float(roe) * 100.0, 1) if isinstance(roe, (int, float)) and not math.isnan(roe) else None,
                "inst_pct": round(float(inst) * 100.0, 1) if isinstance(inst, (int, float)) and not math.isnan(inst) else None,
                "earnings_date": earn_date_str,
                "earnings_days_left": earn_days_left,
                "earnings_soon": earn_soon,
            }
        except Exception:
            return sym, {
                "eps_growth_yoy": None, "rev_growth_yoy": None, "roe_pct": None, "inst_pct": None,
                "earnings_date": None, "earnings_days_left": None, "earnings_soon": False,
            }

    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futs = [pool.submit(_one, s) for s in symbols]
        for fut in as_completed(futs):
            sym, data = fut.result()
            out[sym] = data
    return out


def evaluate_four_traders(
    item: dict[str, Any],
    leading_sectors: list[str],
    regime: str = "GREEN",
) -> list[dict[str, Any]]:
    """
    Evaluate an actionable NSE stock against 4 world-known momentum traders (Indian market adapted).
    Returns matched traders sorted by grade (A+ -> A -> B) with exact matched criteria.
    """
    if item.get("setup_type") == "Extended":
        return []

    matches: list[dict[str, Any]] = []
    is_micro = str(item.get("book", "CORE")).upper() == "MICROCAP"
    rs = float(item.get("rs_rank", 0.0))
    off52 = float(item.get("pct_off_52w", -100.0))
    above52l = float(item.get("pct_above_52w_low", 0.0))
    vcp = float(item.get("vcp_ratio", 1.0))
    vcp_c = bool(item.get("vcp_contracting", False))
    vol = float(item.get("vol_ratio", 0.0))
    ud = float(item.get("ud_vol_ratio", 1.0))
    bw = int(item.get("base_weeks", 1))
    stage2 = bool(item.get("stage2", False))
    ema_ok = bool(item.get("ema10", 0) > item.get("ema20", 0) > item.get("ema50", 0))
    dist_piv = float(item.get("dist_from_pivot_pct", 0.0))
    dist10 = float(item.get("dist_from_ema10_pct", 0.0))
    dist20 = float(item.get("dist_from_ema20_pct", 0.0))
    adr20 = float(item.get("adr_20_pct", 0.0))
    box_h = float(item.get("darvas_box_height_pct", 99.0))
    ret20 = float(item.get("ret_20d", 0.0))
    ret63 = float(item.get("ret_63d", 0.0))
    ret6m = float(item.get("ret_6m", ret63))
    risk_pct = float(item.get("risk_pct", 10.0))
    stype = str(item.get("setup_type", ""))
    is_pp = bool(item.get("volume_confirmed", False))
    turn_cr = float(item.get("turnover_cr", 0.0))

    eps_g = item.get("eps_growth_yoy")
    rev_g = item.get("rev_growth_yoy")
    roe = item.get("roe_pct")
    fund_strong = (
        (isinstance(eps_g, (int, float)) and eps_g >= 20.0)
        or (isinstance(rev_g, (int, float)) and rev_g >= 20.0)
        or (isinstance(roe, (int, float)) and roe >= 15.0)
    )

    in_lead_sector = bool(leading_sectors) and industry_matches_leading_sectors(
        str(item.get("industry", "")), leading_sectors or []
    )

    # v1 Freeze Common Gate across all styles: Stage 2 + Turnover >= 10Cr (5Cr Micro) + ADR >= 2.5%
    adr_floor_ok = adr20 >= 2.5
    min_turn_common = 5.0 if is_micro else 10.0
    common_aplus_ok = stage2 and (turn_cr >= min_turn_common) and adr_floor_ok

    # ── 1. Mark Minervini (SEPA / VCP — U3 Calibrated) ──────────────────
    tt_score = int(item.get("minervini_tt_score", 0))
    tight_vcp = vcp <= 0.85 or (vcp <= 0.95 and vcp_c)
    min_grade = None
    if (
        tt_score >= 7
        and stage2
        and tight_vcp
        and rs >= (80.0 if is_micro else 82.0)
        and off52 >= -18.0
        and dist20 <= 8.0
        and common_aplus_ok
    ):
        min_grade = "A+"
    elif tt_score >= 6 and stage2 and (vcp <= 0.95 or vcp_c) and rs >= 75.0 and off52 >= -22.0:
        min_grade = "A"
    elif tt_score >= 6 and stage2 and vcp <= 1.00 and rs >= 70.0:
        min_grade = "B"

    if min_grade:
        reasons = [f"Trend {tt_score}/8", f"VCP {vcp:.2f}" + (" (Contracting)" if vcp_c else ""), f"RS {rs:.0f}", f"ADR {adr20:.1f}%"]
        if isinstance(eps_g, (int, float)):
            reasons.append(f"Qtr EPS {eps_g:+.0f}%")
        matches.append({
            "key": "minervini",
            "name": "Mark Minervini",
            "system": "SEPA / VCP",
            "grade": min_grade,
            "reasons": reasons,
        })

    # ── 2. William O'Neil (CAN SLIM — U3 ADR Floor) ─────────────────────
    min_turn = 5.0 if is_micro else 10.0
    oneil_grade = None
    if (
        stage2
        and turn_cr >= min_turn
        and rs >= (82.0 if is_micro else 85.0)
        and (in_lead_sector or rs >= 90.0 or not leading_sectors)
        and off52 >= -10.0
        and bw >= 5
        and ud >= 1.30
        and (vol >= 1.35 or is_pp or ud >= 1.50 or fund_strong)
        and adr_floor_ok
        and regime != "RED"
    ):
        oneil_grade = "A+"
    elif stage2 and turn_cr >= 5.0 and rs >= 80.0 and off52 >= -15.0 and bw >= 4 and ud >= 1.15 and adr_floor_ok:
        oneil_grade = "A"
    elif stage2 and rs >= 75.0 and off52 >= -20.0 and ud >= 1.05:
        oneil_grade = "B"

    if oneil_grade:
        reasons = [f"RS {rs:.0f}", f"U/D {ud:.2f}x", f"{bw}w Base", f"ADR {adr20:.1f}%"]
        if in_lead_sector:
            reasons.append("Lead Sector")
        if isinstance(eps_g, (int, float)):
            reasons.append(f"EPS {eps_g:+.0f}%")
        elif isinstance(rev_g, (int, float)):
            reasons.append(f"Rev {rev_g:+.0f}%")
        matches.append({
            "key": "oneil",
            "name": "William O'Neil",
            "system": "CAN SLIM",
            "grade": oneil_grade,
            "reasons": reasons,
        })

    # ── 3. Nicolas Darvas (Box Theory — U3 ADR Floor) ───────────────────
    box_cap_ap = 22.0 if is_micro else 16.0
    box_cap_a = 26.0 if is_micro else 20.0
    box_cap_b = 30.0 if is_micro else 24.0
    darvas_grade = None
    if (
        off52 >= -6.0
        and box_h <= box_cap_ap
        and bw >= 3
        and above52l >= 50.0
        and rs >= (82.0 if is_micro else 85.0)
        and -2.5 <= dist_piv <= 2.5
        and (vol >= 1.40 or ud >= 1.25)
        and (common_aplus_ok if is_micro else adr_floor_ok)
    ):
        darvas_grade = "A+"
    elif (
        off52 >= -10.0
        and box_h <= box_cap_a
        and bw >= 2
        and above52l >= 35.0
        and rs >= 78.0
        and -3.5 <= dist_piv <= 2.5
        and adr_floor_ok
    ):
        darvas_grade = "A"
    elif off52 >= -15.0 and box_h <= box_cap_b and above52l >= 25.0 and rs >= 70.0:
        darvas_grade = "B"

    if darvas_grade:
        reasons = [
            f"Box {box_h:.1f}%",
            f"+{above52l:.0f}% off 52W L",
            f"{off52:+.1f}% 52W H",
            f"ADR {adr20:.1f}%",
        ]
        matches.append({
            "key": "darvas",
            "name": "Nicolas Darvas",
            "system": "Box Theory",
            "grade": darvas_grade,
            "reasons": reasons,
        })

    # ── 4. Kristjan Kullamägi (Qullamaggie) ─────────────────────────────
    # v1.1-B1: Core uses original Qullamaggie A+ (allows EMA Pullback, no Stage 2/10Cr gate)
    #          Microcap keeps Strict Qullamaggie A+ + Common Gate (best Combined Calmar 2.40)
    qulla_grade = None
    if is_micro:
        qulla_ap_ok = (
            common_aplus_ok
            and ema_ok
            and rs >= 88.0
            and (ret63 >= 30.0 or ret6m >= 50.0)
            and adr20 >= 3.5
            and 2 <= bw <= 8
            and (vcp <= 0.85 or vcp_c)
            and (vol <= 0.90 or vol >= 1.40)
            and abs(dist10) <= 5.0
        )
    else:
        qulla_ap_ok = (
            ema_ok
            and rs >= 90.0
            and (ret63 >= 30.0 or ret6m >= 50.0)
            and adr20 >= 3.5
            and (vcp <= 0.85 or vcp_c or stype == "EMA Pullback")
            and abs(dist10) <= 5.0
        )
    if qulla_ap_ok:
        qulla_grade = "A+"
    elif (
        ema_ok
        and rs >= 85.0
        and (ret63 >= 20.0 or ret6m >= 35.0 or ret20 >= 15.0)
        and adr20 >= 3.0
        and abs(dist20) <= 6.0
    ):
        qulla_grade = "A"
    elif (
        ema_ok
        and rs >= 80.0
        and (ret63 >= 15.0 or ret6m >= 25.0 or ret20 >= 12.0)
        and adr20 >= 2.5
    ):
        qulla_grade = "B"

    if qulla_grade:
        reasons = [
            f"RS {rs:.0f}",
            f"ADR {adr20:.1f}%",
            f"3M {ret63:+.0f}% / 6M {ret6m:+.0f}%",
            f"10EMA {dist10:+.1f}%",
        ]
        matches.append({
            "key": "qullamaggie",
            "name": "Qullamaggie",
            "system": "Momentum Flag",
            "grade": qulla_grade,
            "reasons": reasons,
        })

    if item.get("rs_short_history"):
        for match in matches:
            if match["grade"] == "A+":
                match["grade"] = "A"
                match["reasons"].append("Under 12M history: max A")

    grade_rank = {"A+": 3, "A": 2, "B": 1}
    matches.sort(key=lambda m: grade_rank.get(m["grade"], 0), reverse=True)
    return matches


def build_fundamental_note(fdata: dict[str, float | None]) -> tuple[str, str]:
    """U4: Non-blocking fundamental hygiene note (never skips stocks; adds CAUTION / PASS / CHECK note)."""
    eps_g = fdata.get("eps_growth_yoy")
    rev_g = fdata.get("rev_growth_yoy")
    roe = fdata.get("roe_pct")

    cautions: list[str] = []
    positives: list[str] = []
    if isinstance(eps_g, (int, float)):
        if eps_g < 0.0:
            cautions.append(f"Qtr EPS {eps_g:+.0f}%")
        elif eps_g >= 15.0:
            positives.append(f"Qtr EPS {eps_g:+.0f}%")
    if isinstance(rev_g, (int, float)):
        if rev_g < 0.0:
            cautions.append(f"Sales {rev_g:+.0f}%")
        elif rev_g >= 15.0:
            positives.append(f"Sales {rev_g:+.0f}%")
    if isinstance(roe, (int, float)):
        if roe < 10.0:
            cautions.append(f"ROE {roe:.0f}%")
        elif roe >= 15.0:
            positives.append(f"ROE {roe:.0f}%")

    if cautions:
        return "CAUTION", f"Note: {', '.join(cautions)} — check Screener & pledge"
    if positives:
        return "PASS", f"Fundamentals OK: {', '.join(positives)}"
    return "CHECK", "Verify Qtr EPS/Sales & promoter pledge on Screener"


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
    ipo_info: dict[str, Any] | None = None,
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
    rs_short_history = len(close) < 253
    ret252 = float((last_close / float(close.iloc[-253]) - 1.0) * 100.0) if not rs_short_history else ret126
    # v1.2: RS = 3-month + 6-month + 12-month return, percentile-ranked inside the book (see classify_and_enrich).
    # The index return is the same for every stock on a given day, so subtracting it would not change any rank.
    # Under 12 months of history the 6-month return stands in, and the stock cannot get an A+ (not backtested).
    rs_raw = ret63 + ret126 + ret252

    # RS New High (20-session RS line breakout vs benchmark)
    rs_new_high = False
    if bench_series is not None:
        aligned_bench = bench_series.reindex(df.index).ffill()
        rs_line = (close / aligned_bench).dropna()
        if len(rs_line) >= 22:
            rs_new_high = bool(float(rs_line.iloc[-1]) > float(rs_line.iloc[-21:-1].max()))

    # 52-Week High / Low & Minervini SMA Trend Template (50 / 150 / 200 SMA)
    high_52w = float(high.iloc[-min(len(high), 252) :].max())
    low_52w = float(low.iloc[-min(len(low), 252) :].min())
    pct_off_52w = round(((last_close - high_52w) / high_52w) * 100.0, 2) if high_52w > 0 else 0.0
    pct_above_52w_low = round(((last_close - low_52w) / low_52w) * 100.0, 2) if low_52w > 0 else 0.0

    sma50 = float(close.rolling(50).mean().iloc[-1])
    sma150 = float(close.rolling(150).mean().iloc[-1]) if len(close) >= 150 else ema50
    sma200_s = close.rolling(200).mean()
    sma200 = float(sma200_s.iloc[-1]) if len(close) >= 200 and not math.isnan(sma200_s.iloc[-1]) else ema200
    sma200_rising = bool(
        len(sma200_s.dropna()) >= 22 and float(sma200_s.iloc[-1]) > float(sma200_s.iloc[-21])
    )
    adr_20_pct = round(float(((high.iloc[-20:] / low.iloc[-20:]) - 1.0).mean() * 100.0), 2)

    # Multi-stage VCP range contraction (10D < 20D < 40D range)
    rng_10 = (float(high.iloc[-10:].max()) - float(low.iloc[-10:].min())) / last_close
    rng_20 = (float(high.iloc[-20:].max()) - float(low.iloc[-20:].min())) / last_close
    rng_40 = (float(high.iloc[-min(len(high), 40):].max()) - float(low.iloc[-min(len(low), 40):].min())) / last_close
    vcp_contracting = bool(rng_10 <= rng_20 * 0.85 and rng_20 <= rng_40 * 0.90)

    # Darvas Box (prior 20 sessions horizontal range)
    darvas_box_high = round(float(high.iloc[-21:-1].max()), 2)
    darvas_box_low = round(float(low.iloc[-21:-1].min()), 2)
    darvas_box_height_pct = (
        round(((darvas_box_high - darvas_box_low) / darvas_box_high) * 100.0, 2)
        if darvas_box_high > 0 else 99.0
    )

    # Minervini 8-point Trend Template score (7 price/MA checks + RS check added in classify_and_enrich)
    minervini_tt_base = int(sum([
        last_close > sma150 and last_close > sma200,
        sma150 > sma200,
        sma200_rising,
        sma50 > sma150 and sma50 > sma200,
        last_close > sma50,
        pct_above_52w_low >= 30.0,
        pct_off_52w >= -25.0,
    ]))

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
    dc20_low = round(float(low.iloc[-21:-1].min()), 2) if len(low) >= 21 else round(float(low.iloc[:-1].min()), 2)
    st_10_3, _st_dir = compute_supertrend_sma(df, period=10, mult=3.0)
    st_10_4, _st_dir4 = compute_supertrend_sma(df, period=10, mult=4.0)

    # Base weeks: days in the last 40 whose prior close sat within 75%-101.5% of that day's pivot, / 5 (max 8).
    # Must stay identical to the backtest (precompute_book / backtest_v11b1.py).
    p20_s = high.shift(1).rolling(20).max()
    p50_s = high.shift(1).rolling(50).max()
    piv_s = p20_s.where((p50_s - p20_s) / p20_s > 0.06, p50_s)
    prev_close = close.shift(1)
    in_base = (prev_close >= piv_s * 0.75) & (prev_close <= piv_s * 1.015)
    base_weeks = max(1, int(round(float(in_base.iloc[-40:].sum()) / 5.0)))

    dist_from_pivot_pct = ((last_close - pivot) / pivot) * 100.0
    dist_from_ema10_pct = ((last_close - ema10) / ema10) * 100.0
    dist_from_ema20_pct = ((last_close - ema20) / ema20) * 100.0
    lc_risk = compute_lc_gap_risk(df, price_band, adr_20_pct, turnover_cr, cap_tier)

    return {
        "symbol": symbol,
        "company": company,
        "industry": industry,
        "sector_tag": industry_to_primary_sector(industry),
        "cap_tier": cap_tier,
        "price_band": price_band,
        "lc_risk_level": lc_risk["lc_risk_level"],
        "lc_risk_note": lc_risk["lc_risk_note"],
        "lc_gap_hits_60d": lc_risk["lc_gap_hits_60d"],
        "is_ipo": bool((ipo_info or {}).get("is_ipo", False)),
        "listing_date": (ipo_info or {}).get("listing_date"),
        "ipo_lockin_6m_date": (ipo_info or {}).get("ipo_lockin_6m_date"),
        "ipo_lockin_days_left": (ipo_info or {}).get("ipo_lockin_days_left"),
        "ipo_lockin_status": (ipo_info or {}).get("ipo_lockin_status"),
        "ipo_lockin_note": (ipo_info or {}).get("ipo_lockin_note", ""),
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
        "low_52w": round(low_52w, 2),
        "pct_off_52w": pct_off_52w,
        "pct_above_52w_low": pct_above_52w_low,
        "adr_20_pct": adr_20_pct,
        "vcp_contracting": vcp_contracting,
        "darvas_box_high": darvas_box_high,
        "darvas_box_low": darvas_box_low,
        "darvas_box_height_pct": darvas_box_height_pct,
        "minervini_tt_base": minervini_tt_base,
        "rs_new_high": rs_new_high,
        "ret_20d": round(ret20, 2),
        "ret_2m": round(ret42, 2),
        "ret_63d": round(ret63, 2),
        "ret_6m": round(ret126, 2),
        "ret_1y": round(ret252, 2),
        "rs_raw": rs_raw,
        "rs_short_history": rs_short_history,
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


# ── v1.4 paper lists: "New rules" tag and Calm Momentum 20 ──────────────────────────────
def new_rules_tags(r: dict[str, Any], is_micro: bool, trader_matches: list[dict[str, Any]], is_extended: bool) -> list[dict[str, str]]:
    """
    Paper-only "New rules" tag. It never changes a grade, a stop or the buy order.
    Qullamaggie = today's A+ AND within 10% of the 52-week high. Minervini = today's A+, unchanged.
    O'Neil = a real breakout: close 0-5% above the pivot on 1.4x volume, RS 80+, base of 7+ weeks.
    """
    tags: list[dict[str, str]] = []
    if r.get("rs_short_history"):
        return tags
    aplus = {m["key"] for m in trader_matches if m["grade"] == "A+"}
    if not is_extended and "qullamaggie" in aplus and r["pct_off_52w"] >= -10.0:
        tags.append({"key": "qullamaggie", "name": "Qullamaggie", "why": f"A+ and {abs(r['pct_off_52w']):.1f}% below 52W high"})
    if (
        r["ema10"] > r["ema20"] > r["ema50"]
        and r["turnover_cr"] >= (5.0 if is_micro else 10.0)
        and r["adr_20_pct"] >= 2.5
        and r["rs_rank"] >= 80.0
        and r["base_weeks"] >= 7
        and r["pct_off_52w"] >= -15.0
        and 0.0 < r["dist_from_pivot_pct"] <= 5.0
        and r["vol_ratio"] >= 1.4
    ):
        tags.append({"key": "oneil", "name": "O'Neil", "why": f"Broke out +{r['dist_from_pivot_pct']:.1f}% above pivot on {r['vol_ratio']}x volume"})
    if not is_extended and "minervini" in aplus:
        tags.append({"key": "minervini", "name": "Minervini", "why": "A+ (rule unchanged)"})
    order = ["qullamaggie", "minervini", "oneil"] if is_micro else ["qullamaggie", "oneil", "minervini"]
    return sorted(tags, key=lambda t: order.index(t["key"]))


def build_new_rules_list(records: list[dict[str, Any]], items: list[dict[str, Any]], price_wrong: dict[str, Any] | None = None) -> list[dict[str, Any]]:
    """Adds `new_rules` to every setup card and returns the full list, including breakouts the normal feed leaves out."""
    by_sym = {it["symbol"]: it for it in items}
    rows = []
    for r in records:
        if "rs_rank" not in r:
            continue
        it = by_sym.get(r["symbol"])
        is_micro = r["book"] == "MICROCAP"
        tags = new_rules_tags(r, is_micro, (it or {}).get("trader_matches", []), (it or {}).get("setup_type") == "Extended")
        if it is not None:
            it["new_rules"] = tags
        if not tags:
            continue
        c = r["close"]
        if is_micro:
            sl = min(12.0, max(8.0, (c - min(r["base_low_10"], c - 2.0 * r["atr14"])) / c * 100.0))
            hard = sl
        else:
            sl = min(8.0, max(4.0, 1.25 * r["adr_20_pct"]))
            hard = min(10.0, sl + 2.0)
        rows.append({
            "symbol": r["symbol"], "company": r["company"], "industry": r["industry"], "book": r["book"], "tags": tags,
            "close": c, "rs_rank": r["rs_rank"], "pct_off_52w": r["pct_off_52w"], "dist_from_pivot_pct": r["dist_from_pivot_pct"],
            "vol_ratio": r["vol_ratio"], "adr_20_pct": r["adr_20_pct"], "sl_pct": round(sl, 2), "stop": round(c * (1 - sl / 100), 2),
            "gtt": round(c * (1 - hard / 100), 2), "setup_type": (it or {}).get("setup_type") or "Not in feed",
            "earnings_date": (it or {}).get("earnings_date"), "earnings_soon": bool((it or {}).get("earnings_soon")),
            "asm": r.get("surveillance_flag") == "ASM", "lc_risk_level": r.get("lc_risk_level", "LOW"),
            "price_mismatch": bool((price_wrong or {}).get(r["symbol"])),
        })
    prio = {"CORE": {"qullamaggie": 0, "oneil": 1, "minervini": 2}, "MICROCAP": {"qullamaggie": 0, "minervini": 1, "oneil": 2}}
    rows.sort(key=lambda x: (x["book"], prio[x["book"]][x["tags"][0]["key"]], -x["rs_rank"]))
    return rows


CALM_TOP, CALM_KEEP, CALM_TRAIL, CALM_MIN_TURN, CALM_MIN_PRICE = 20, 40, 0.25, 10.0, 20.0


def calm_momentum(
    ohlcv_map: dict[str, pd.DataFrame],
    info: dict[str, dict[str, str]],
    prev: dict[str, Any] | None,
    data_ok: bool = True,
) -> dict[str, Any] | None:
    """
    Calm Momentum 20 (paper portfolio). `info` holds the index stocks; "ok" False = may not be bought (GSM, low band).
    Month end: among the calmer half of the list (6-month daily volatility), rank by average of 6M and 12M return
    divided by volatility. Keep holdings still in the top 40, fill up to 20 from the top, trade at the next open.
    In between: sell at the next open after a close 25% below the highest close since buying.
    `prev` is this function's last result. Only symbols and entry dates are trusted from it, so price adjustments
    (splits, bonuses) are picked up again on every run.
    """
    frames = {}
    for sym in info:
        d = ohlcv_map.get(f"{sym}.NS")
        if d is not None and len(d) >= 130:
            d = d[~d.index.duplicated(keep="last")].sort_index()
            d.index = pd.DatetimeIndex(pd.to_datetime(d.index)).tz_localize(None).normalize()
            frames[sym] = d
    if len(frames) < 100:
        return prev
    px = {k: pd.DataFrame({s: d[k] for s, d in frames.items()}).sort_index() for k in ("Open", "High", "Low", "Close", "Volume")}
    have = px["Close"].notna().mean(axis=1)
    days = have.index[have >= 0.5]                       # real trading days only
    px = {k: v.loc[days] for k, v in px.items()}
    raw, close = px["Close"], px["Close"].ffill()
    vol = raw.pct_change(fill_method=None).rolling(126, min_periods=120).std()
    turn = (raw * px["Volume"]).rolling(20).mean() / 1e7
    ret6, ret12 = close / close.shift(126) - 1, close / close.shift(252) - 1
    score = (ret6 + ret12) / 2 / vol

    allowed = pd.Series({s: info[s].get("ok", True) for s in close.columns}).astype(bool)

    def ranking(day: Any) -> list[str]:
        calm = vol.loc[day].where(allowed).rank(pct=True) <= 0.5
        ok = calm & raw.loc[day].notna() & (turn.loc[day] >= CALM_MIN_TURN) & (raw.loc[day] >= CALM_MIN_PRICE)
        return list(score.loc[day].where(ok).dropna().sort_values(ascending=False).index)

    iso = lambda t: pd.Timestamp(t).date().isoformat()
    num = lambda x, n=2: None if x is None or pd.isna(x) else round(float(x), n)
    held: dict[str, dict[str, Any]] = {}
    closed: list[dict[str, Any]] = []
    signal_day = None
    first = next((i for i in range(len(days) - 1, 0, -1) if days[i].month != days[i - 1].month), None)
    if first is None:
        return prev
    if not data_ok and not prev:
        return None
    start = first                                        # first run: begin with the list of the last month end
    done = pd.Timestamp(prev["as_of"]) if prev and prev.get("as_of") else None
    if done is not None and done >= days[0]:
        held = {h["symbol"]: dict(entry_date=pd.Timestamp(h["entry_date"]), entry=h["entry"], peak=h["peak"], last=h.get("close")) for h in prev.get("holdings", [])}
        closed = list(prev.get("closed", []))
        signal_day = prev.get("list_date")
        start = int((days <= done).sum())

    def refresh(sym: str, upto: Any) -> None:
        h = held[sym]
        if sym in close.columns and h["entry_date"] in days:
            o = px["Open"].at[h["entry_date"], sym]
            h["entry"] = float(o) if pd.notna(o) and o > 0 else h["entry"]
            seg = close[sym].loc[h["entry_date"]:upto].dropna()
            h["peak"] = float(seg.max()) if len(seg) else h["peak"]

    def below_trail(sym: str, day: Any) -> bool:
        return sym in close.columns and pd.notna(close.at[day, sym]) and close.at[day, sym] < held[sym]["peak"] * (1 - CALM_TRAIL)

    def plan(day: Any) -> tuple[list[str], list[str], list[str], list[str]]:
        rk = ranking(day)
        pool, hit = rk[:CALM_KEEP], [s for s in held if below_trail(s, day)]
        keep = [s for s in held if s in pool and s not in hit]
        buys = [s for s in pool if s not in keep and s not in hit][: max(0, CALM_TOP - len(keep))]
        return rk, keep, buys, [s for s in held if s not in keep]

    if data_ok:
        for i in range(start, len(days)):
            d, y = days[i], days[i - 1]
            for s in list(held):
                refresh(s, y)
            buys: list[str] = []
            sells = {s: "25% below peak" for s in held if below_trail(s, y)}
            if d.month != y.month:
                _, keep, buys, out = plan(y)
                sells.update({s: "Left the top 40" for s in out if s not in sells})
                signal_day = iso(y)
            for s, why in sells.items():
                gone = s not in close.columns            # no data any more: closed at the last known price
                o = held[s].get("last") or held[s]["entry"] if gone else px["Open"].at[d, s]
                if not gone and (pd.isna(o) or o <= 0 or px["High"].at[d, s] == px["Low"].at[d, s]):
                    continue                             # no trade possible today: tried again next day
                h = held.pop(s)
                closed.insert(0, dict(symbol=s, entry_date=iso(h["entry_date"]), exit_date=iso(d), entry=num(h["entry"]), exit=num(o), pct=num((o / h["entry"] - 1) * 100, 1), why=why))
            for s in buys:
                o = px["Open"].at[d, s]
                if len(held) < CALM_TOP and pd.notna(o) and o > 0 and px["High"].at[d, s] != px["Low"].at[d, s]:
                    held[s] = dict(entry_date=d, entry=float(o), peak=float(close.at[d, s]))
    else:
        return {**prev, "stale": True}

    last = days[-1]
    for s in held:
        refresh(s, last)
    rk, keep, buys, out = plan(last)
    pos = {s: i + 1 for i, s in enumerate(rk)}
    nxt = last + pd.offsets.BDay(1)

    def row(s: str) -> dict[str, Any]:
        v = lambda f: num(f.at[last, s] * 100, 1) if s in f.columns else None
        return dict(symbol=s, company=info.get(s, {}).get("company", s), industry=info.get(s, {}).get("industry", ""), rank=pos.get(s),
                    close=num(close.at[last, s]) if s in close.columns else None, ret_6m=v(ret6), ret_12m=v(ret12), daily_move=num(vol.at[last, s] * 100, 2) if s in vol.columns else None,
                    turnover_cr=num(turn.at[last, s], 1) if s in turn.columns else None)

    holdings = []
    for s, h in held.items():
        x = row(s)
        c = x["close"] or h["entry"]
        lvl = h["peak"] * (1 - CALM_TRAIL)
        action = "SELL" if below_trail(s, last) else "HOLD"
        holdings.append({**x, "entry_date": iso(h["entry_date"]), "entry": num(h["entry"]), "peak": num(h["peak"]), "exit_level": num(lvl),
                         "pnl_pct": num((c / h["entry"] - 1) * 100, 1), "room_pct": num((c / lvl - 1) * 100, 1), "action": action})
    holdings.sort(key=lambda x: (x["rank"] is None, x["rank"] or 0))
    return {
        "as_of": iso(last), "list_date": signal_day, "stale": False, "paper_only": True,
        "last_day_of_month": bool(nxt.month != last.month),
        "holdings": holdings, "closed": closed[:40],
        "if_rebalanced_today": {"keep": keep, "buy": buys, "sell": out},
        "ranking": [row(s) for s in rk[:CALM_KEEP]], "eligible": len(rk),
    }


def setup_rank_key(x: dict[str, Any]) -> tuple[Any, ...]:
    """
    v1.2 buy order. Core: Qullamaggie > O'Neil > Minervini > Darvas A+. Microcap: Qullamaggie > Minervini > O'Neil > Darvas A+.
    Inside a tier the highest RS wins (ADR is no longer used). "Overall A+" was never backtested, so it ranks with grade A.
    """
    if x.get("setup_type") == "Extended" or x.get("setup_grade") == "WAIT":
        return (0, x.get("rs_rank", 0.0), x.get("setup_score", 0))
    tm = x.get("trader_matches", [])
    aplus = {m["key"] for m in tm if m["grade"] == "A+"}
    is_micro = str(x.get("book", "CORE")).upper() == "MICROCAP"
    order = ["qullamaggie", "minervini", "oneil", "darvas"] if is_micro else ["qullamaggie", "oneil", "minervini", "darvas"]
    tier = next((6 - i for i, key in enumerate(order) if key in aplus), 0)
    if not tier:
        tier = 2 if x.get("setup_grade") in {"A+", "A"} or any(m["grade"] == "A" for m in tm) else 1
    return (tier, x.get("rs_rank", 0.0), x.get("setup_score", 0))


def classify_and_enrich(
    records: list[dict[str, Any]],
    tradepulse_url: str,
    size_multiplier: float,
    leading_sectors: list[str] | None = None,
    regime: str = "GREEN",
    fetch_fundamentals: bool = True,
    core_rs_pool: list[float] | None = None,
    micro_rs_pool: list[float] | None = None,
    micro_size_multiplier: float | None = None,
    micro_regime: str | None = None,
    nse_result_dates: dict[str, str] | None = None,
    price_mismatch: dict[str, Any] | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    if not records:
        return [], [], [], []

    def _is_micro_rec(rec: dict[str, Any]) -> bool:
        ct = rec.get("cap_tier")
        if ct == "NIFTY MICROCAP 250":
            return True
        if ct == "RECENT IPO":
            return float(rec.get("turnover_cr", 0.0)) < 10.0
        return False

    core_recs = [r for r in records if not _is_micro_rec(r)]
    micro_recs = [r for r in records if _is_micro_rec(r)]
    core_rs = (
        np.array(core_rs_pool, dtype=float)
        if core_rs_pool
        else (np.array([r["rs_raw"] for r in core_recs], dtype=float) if core_recs else np.array([0.0]))
    )
    micro_rs = (
        np.array(micro_rs_pool, dtype=float)
        if micro_rs_pool
        else (np.array([r["rs_raw"] for r in micro_recs], dtype=float) if micro_recs else np.array([0.0]))
    )
    breakout_ready: list[dict[str, Any]] = []
    ema_pullback: list[dict[str, Any]] = []
    pocket_pivots: list[dict[str, Any]] = []
    extended: list[dict[str, Any]] = []

    for r in records:
        is_micro = _is_micro_rec(r)
        book = "MICROCAP" if is_micro else "CORE"
        rs_pool = micro_rs if is_micro else core_rs
        rs_rank = round(float((rs_pool <= r["rs_raw"]).mean() * 100.0), 1)
        r["rs_rank"] = rs_rank
        r["book"] = book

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
            "lc_risk_level": r.get("lc_risk_level", "LOW"),
            "lc_risk_note": r.get("lc_risk_note", ""),
            "lc_gap_hits_60d": int(r.get("lc_gap_hits_60d", 0)),
            "surveillance_flag": r.get("surveillance_flag"),
            "surveillance_note": r.get("surveillance_note", ""),
            "is_ipo": bool(r.get("is_ipo", False)),
            "listing_date": r.get("listing_date"),
            "ipo_lockin_6m_date": r.get("ipo_lockin_6m_date"),
            "ipo_lockin_days_left": r.get("ipo_lockin_days_left"),
            "ipo_lockin_status": r.get("ipo_lockin_status"),
            "ipo_lockin_note": r.get("ipo_lockin_note", ""),
            "setup_type": setup_type,
            "strategies": strategies,
            "close": close,
            "rs_rank": rs_rank,
            "rs_new_high": r["rs_new_high"],
            "high_52w": r["high_52w"],
            "low_52w": r["low_52w"],
            "pct_off_52w": r["pct_off_52w"],
            "pct_above_52w_low": r["pct_above_52w_low"],
            "adr_20_pct": r["adr_20_pct"],
            "vcp_contracting": r["vcp_contracting"],
            "darvas_box_high": r["darvas_box_high"],
            "darvas_box_low": r["darvas_box_low"],
            "darvas_box_height_pct": r["darvas_box_height_pct"],
            "minervini_tt_score": r["minervini_tt_base"] + (1 if rs_rank >= 75.0 else 0),
            "ret_20d": r["ret_20d"],
            "ret_2m": r["ret_2m"],
            "ret_63d": r["ret_63d"],
            "ret_6m": r["ret_6m"],
            "ret_1y": None if r["rs_short_history"] else r["ret_1y"],
            "rs_short_history": r["rs_short_history"],
            "book": book,
            "st_10_3": r["st_10_3"],
            "st_10_4": r["st_10_4"],
            "dc20_low": r["dc20_low"],
            "trail_rule": "Dual Trail (ST 10/4 + 20D Low)" if is_micro else "Dual Trail (ST 10/3 + 20D Low)",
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
            entry_ref = max(close, buy_low) if setup_type in {"Breakout Ready", "Darvas / 52W"} else close
            if is_micro:
                raw_initial_stop = round(min(r["base_low_10"], close - 2.0 * atr14), 2)
                # Measured from the close, like the backtest (not from a pivot the price has not reached yet)
                nat_risk_pct = round(((close - raw_initial_stop) / close) * 100.0, 2)
                if nat_risk_pct <= 0.5 or nat_risk_pct > 15.0:
                    continue
                # Microcap Alpha #2 rule: Adaptive 8.0% - 12.0% stop band
                risk_pct = round(min(12.0, max(8.0, nat_risk_pct)), 2)
            else:
                raw_initial_stop = initial_stop
                nat_risk_pct = round(((entry_ref - raw_initial_stop) / entry_ref) * 100.0, 2)
                # No drop on the chart stop here: Core uses the ADR stop below, and the backtest never filtered on it.
                # v1.1-B1 Core Stop: 1.25x ADR (4-8%) 3:15 PM Close SL (used for ₹2,000 sizing & BE@+2R)
                # + +2% Hard Intraday GTT safety net (capped 10%)
                close_sl_pct = round(min(8.0, max(4.0, 1.25 * float(r.get("adr_20_pct", 3.0)))), 2)
                hard_gtt_pct = round(min(10.0, close_sl_pct + 2.0), 2)
                risk_pct = close_sl_pct
            if is_micro:
                close_sl_pct = risk_pct
                hard_gtt_pct = risk_pct
            close_stop = round(entry_ref * (1.0 - close_sl_pct / 100.0), 2)
            hard_gtt_stop = round(entry_ref * (1.0 - hard_gtt_pct / 100.0), 2)
            initial_stop = close_stop
            risk_per_share = max(entry_ref - close_stop, 0.01)
            be_trigger_2r = round(entry_ref + 2.0 * risk_per_share, 2)

            item.update(
                {
                    "buy_zone": [buy_low, buy_high],
                    "entry_ref": round(entry_ref, 2),
                    "close_stop": close_stop,
                    "close_sl_pct": close_sl_pct,
                    "hard_gtt_stop": hard_gtt_stop,
                    "hard_gtt_pct": hard_gtt_pct,
                    "initial_stop": initial_stop,
                    "raw_initial_stop": raw_initial_stop,
                    "stop_clamped": bool(abs(risk_pct - nat_risk_pct) >= 0.05),
                    "risk_pct": risk_pct,
                    "be_trigger_2r": be_trigger_2r,
                    "target_2r": be_trigger_2r,
                    "target_3r": round(entry_ref + 3.0 * risk_per_share, 2),
                    "size_multiplier": micro_size_multiplier if (is_micro and micro_size_multiplier is not None) else size_multiplier,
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
            item["setup_grade"] = "A" if (grade == "A+" and r["rs_short_history"]) else grade

            if setup_type in {"Breakout Ready", "Darvas / 52W"}:
                breakout_ready.append(item)
            elif setup_type == "Pocket Pivot":
                pocket_pivots.append(item)
            else:
                ema_pullback.append(item)
        else:
            item["setup_score"] = 45
            item["setup_grade"] = "WAIT"
            item["trader_matches"] = []
            item["trader_names"] = []
            item["primary_trader"] = None
            item["primary_trader_grade"] = None
            extended.append(item)

    # Optional fast fundamentals fetch for actionable setups only (for O'Neil CAN SLIM / Minervini SEPA)
    all_actionable = breakout_ready + pocket_pivots + ema_pullback
    fund_map: dict[str, dict[str, float | None]] = {}
    if fetch_fundamentals and all_actionable:
        uniq_syms = list({it["symbol"] for it in all_actionable})
        print(f"[INFO] Enriching {len(uniq_syms)} actionable setups with quarterly EPS/Rev/ROE...")
        fund_map = fetch_actionable_fundamentals(uniq_syms)

    for it in all_actionable:
        fdata = fund_map.get(it["symbol"], {})
        it["eps_growth_yoy"] = fdata.get("eps_growth_yoy")
        it["rev_growth_yoy"] = fdata.get("rev_growth_yoy")
        it["roe_pct"] = fdata.get("roe_pct")
        it["inst_pct"] = fdata.get("inst_pct")
        it["earnings_date"] = fdata.get("earnings_date")
        it["earnings_days_left"] = fdata.get("earnings_days_left")
        it["earnings_soon"] = bool(fdata.get("earnings_soon", False))
        it["earnings_source"] = "YAHOO" if it["earnings_date"] else None
        it["results_calendar_ok"] = nse_result_dates is not None
        official = (nse_result_dates or {}).get(it["symbol"])
        if official:  # the company's own notice to NSE beats Yahoo's estimate
            left = (datetime.fromisoformat(official).date() - datetime.now(IST).date()).days
            it.update(earnings_date=official, earnings_days_left=left, earnings_soon=left <= 7, earnings_source="NSE")
        it["price_mismatch"] = (price_mismatch or {}).get(it["symbol"])
        f_flag, f_note = build_fundamental_note(fdata)
        it["fundamental_flag"] = f_flag
        it["fundamental_note"] = f_note
        t_matches = evaluate_four_traders(it, leading_sectors or [], regime=(micro_regime or regime) if it.get("book") == "MICROCAP" else regime)
        it["trader_matches"] = t_matches
        it["trader_names"] = [m["name"] for m in t_matches]
        it["primary_trader"] = t_matches[0]["name"] if t_matches else None
        it["primary_trader_grade"] = t_matches[0]["grade"] if t_matches else None

    rank_key = setup_rank_key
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
    mr = payload.get("market_regime", {})
    cb = mr.get("core_breadth_pct")
    mb = mr.get("micro_breadth_pct")
    br_line = (
        f"Breadth >50EMA: Core {cb}% ({mr.get('core_breadth_mode', 'FULL')}) | Micro {mb}% ({mr.get('micro_breadth_mode', 'FULL')})"
        if cb is not None else ""
    )
    lines = [
        f"NSE Stock Scanner ({payload['scan_date_ist']})",
        f"Regime: {regime} | Sectors: {sectors}",
    ]
    if br_line:
        lines.append(br_line)
    lines.append("")

    action_mode = mr.get("action_mode", "")
    if regime == "NO_DATA" or payload.get("data_stale") or action_mode in {"NO_DATA_DO_NOT_TRADE", "STALE_DATA_DO_NOT_TRADE"}:
        lines.append(f"⚠ DATA WARNING ({action_mode or regime}): Last candle {payload.get('last_candle_date') or 'MISSING'} — DO NOT TRADE until scanner refreshes cleanly.")
        text = "\n".join(lines)
        try:
            requests.post(f"https://api.telegram.org/bot{token}/sendMessage", json={"chat_id": chat_id, "text": text}, timeout=15)
        except Exception as exc:
            print(f"[WARN] Telegram alert failed: {exc}")
        return

    if regime == "RED":
        lines.append("Core is RED — Watchlist only (no fresh Core buys).")
    elif not mr.get("core_regime_confirmed", True):
        lines.append("Core is on Day 1 after RED — WAIT for Day 2 before buying.")
    if mr.get("micro_regime") in {"RED", "NO_DATA"}:
        lines.append(f"Microcap is {mr.get('micro_regime')} — no fresh Microcap buys.")
    elif not mr.get("micro_regime_confirmed", True):
        lines.append("Microcap is on Day 1 after RED — WAIT for Day 2 before buying.")
    if payload.get("benchmark_behind"):
        lines.append("Note: Nifty 500 data is a day behind the stock data.")
    pc = payload.get("nse_price_check") or {}
    if pc.get("mismatched"):
        lines.append(f"Note: {pc['mismatched']} stock prices differ from NSE by over 1%: {', '.join(list(pc['symbols'])[:8])}")

    def fmt_row(s: dict[str, Any]) -> str:
        rs_star = "★" if s.get("rs_new_high") else ""
        t_tags = ", ".join(f"{m['name']} {m['grade']}" for m in s.get("trader_matches", [])[:2])
        t_str = f" | {t_tags}" if t_tags else ""
        if s.get("fundamental_flag") == "CAUTION":
            t_str += " [⚠ Fund. Note]"
        gtt_str = (
            f" | GTT ₹{s['hard_gtt_stop']} ({s['hard_gtt_pct']}%)"
            if s.get("hard_gtt_stop") and s.get("hard_gtt_stop") != s.get("initial_stop")
            else ""
        )
        return (
            f"• [{s.get('setup_grade', 'A')} {s.get('setup_score', 0)}] {s['symbol']} ({s.get('cap_tier', '').replace('NIFTY ', '')}) "
            f"(RS {s['rs_rank']}{rs_star}, 6M {s.get('ret_6m', s['ret_63d']):+.0f}%) "
            f"| Buy ₹{s['buy_zone'][0]}–{s['buy_zone'][1]} | Close SL ₹{s['initial_stop']} ({s['risk_pct']}%){gtt_str} | BE ₹{s['be_trigger_2r']}{t_str}"
        )

    actionable = [s for s in payload.get("setups", []) if s.get("setup_type") != "Extended"]
    def _is_top_aplus(s: dict[str, Any]) -> bool:
        return any(m.get("grade") == "A+" for m in s.get("trader_matches", []))

    core_aplus = [s for s in actionable if _is_top_aplus(s) and s.get("book", "CORE") == "CORE"]
    micro_aplus = [s for s in actionable if _is_top_aplus(s) and s.get("book") == "MICROCAP"]
    if core_aplus:
        shown_c = core_aplus[:10]
        lines.append(f"Core Legend A+ ({len(shown_c)} of {len(core_aplus)} | 4-8% ADR SL):")
        lines.extend(fmt_row(s) for s in shown_c)
    if micro_aplus:
        if core_aplus:
            lines.append("")
        shown_m = micro_aplus[:5]
        lines.append(f"Microcap Alpha A+ ({len(shown_m)} of {len(micro_aplus)} | 8-12% SL, Dual ST 10/4 + 20D):")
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
    parser.add_argument("--skip-fundamentals", action="store_true", help="Skip yfinance EPS/Rev/ROE enrichment for actionable setups")
    args = parser.parse_args()

    now_ist = datetime.now(IST)
    print(f"[INFO] Starting NSE Stock Scanner Pro at {now_ist.strftime('%Y-%m-%d %H:%M IST')}")

    sector_override = [s for s in args.sectors.split(",") if s.strip()] if args.sectors else None
    tracker_ctx = extract_tracker_context(args.tracker_dir, args.tracker_url, sector_override)
    leading_sectors = tracker_ctx["leading_sectors"]

    print(f"[INFO] Regime: {tracker_ctx['regime']} | Leading Sectors: {leading_sectors or 'ALL'} | All-Sectors Scan: {args.all_sectors}")

    universe = load_universe(args.universe_cache, refresh=args.refresh_universe)
    equity_listings = fetch_nse_equity_listings()
    if equity_listings:
        existing_syms = set(universe["Symbol"].astype(str).str.upper())
        ipo_rows = []
        today_d = now_ist.date()
        for sym, info in equity_listings.items():
            if sym in existing_syms or info.get("series") != "EQ":
                continue
            ld = info.get("listing_date")
            if ld is None:
                continue
            age_d = (today_d - ld).days
            if 95 <= age_d <= IPO_LOOKBACK_DAYS:
                ipo_rows.append({
                    "Symbol": sym,
                    "Company Name": info.get("company") or sym,
                    "Industry": "IPO / Recent Listing",
                    "CapTier": "RECENT IPO",
                })
        if ipo_rows:
            universe = pd.concat([universe, pd.DataFrame(ipo_rows)], ignore_index=True)
            print(f"[INFO] Added {len(ipo_rows)} recent mainboard NSE IPOs (last {IPO_LOOKBACK_DAYS}d) to scan universe.")

    # Every stock is downloaded, so breadth, RS and the exit monitor never depend on a filter.
    # Sector / circuit-band / GSM filters below only decide which stocks may become buy setups.
    sector_ok = set(universe["Symbol"])
    if leading_sectors and not args.all_sectors:
        matched = set(universe.loc[universe["Industry"].apply(lambda ind: industry_matches_leading_sectors(ind, leading_sectors)), "Symbol"])
        if len(matched) >= 15:
            sector_ok = matched
        else:
            print(f"[WARN] Sector filter matched only {len(matched)} stocks; scanning full universe.")
    known = set(universe["Symbol"])
    extra = [x for x in EXTRA_SYMBOLS if x not in known]
    if extra:
        universe = pd.concat([universe, pd.DataFrame([{"Symbol": x, "Company Name": x, "Industry": "Other", "CapTier": "MONITOR ONLY"} for x in extra])], ignore_index=True)
    blocked: set[str] = set(extra)

    price_bands = fetch_nse_price_bands()
    asm_map, gsm_set = fetch_nse_surveillance()
    band_map: dict[str, str] = {}
    excluded_low_band = 0
    if price_bands:
        for sym in universe["Symbol"].tolist():
            ok, b_str = is_eligible_circuit_band(sym, price_bands)
            band_map[sym] = b_str
            if not ok:
                blocked.add(sym)
                excluded_low_band += 1
        print(f"[INFO] Blocked {excluded_low_band} stocks with <{int(MIN_CIRCUIT_BAND_PCT)}% circuit band / T2T series.")
    if gsm_set:
        gsm_hit = gsm_set & set(universe["Symbol"])
        blocked |= gsm_hit
        print(f"[INFO] Blocked {len(gsm_hit)} GSM surveillance stocks.")

    print(f"[INFO] Scanning {len(universe)} stocks (Next 50 / Midcap 150 / Smallcap 250 / Microcap 250)...")
    bench_series, bench_ret20, bench_ret63 = fetch_benchmark_series()

    yf_tickers = [f"{sym}.NS" for sym in universe["Symbol"].tolist()]
    ohlcv_map = download_ohlcv_batch(yf_tickers, period="18mo")

    # Main candle date of the stock feed, then the two NSE checks that depend on it
    feed_days = sorted(pd.Timestamp(d.index[-1]).date() for d in ohlcv_map.values() if d is not None and not d.empty)
    feed_day = feed_days[len(feed_days) // 2] if feed_days else None
    bench_series, bench_source = complete_benchmark_from_nse(bench_series, feed_day)
    if bench_series is not None and len(bench_series) >= 64:
        bench_ret20 = float((bench_series.iloc[-1] / bench_series.iloc[-21] - 1.0) * 100.0)
        bench_ret63 = float((bench_series.iloc[-1] / bench_series.iloc[-64] - 1.0) * 100.0)
    price_check = check_prices_with_nse(ohlcv_map, feed_day)
    price_wrong = (price_check or {}).get("symbols", {})
    result_dates = fetch_nse_result_dates(now_ist.date())

    analyzed: list[dict[str, Any]] = []
    core_total = core_above50 = core_above50_prev = 0
    micro_total = micro_above50 = micro_above50_prev = 0
    micro_close_series: list[pd.Series] = []
    # RS pools = stocks already in an uptrend, per book, IPOs left out. This is what the backtest ranks
    # (rs_raw.where(uptrend)). Ranking against ALL stocks would roughly double the number of "RS 90+" names.
    core_rs_pool: list[float] = []
    micro_rs_pool: list[float] = []
    exit_monitor: dict[str, dict[str, Any]] = {}
    stock_last_dates: list[Any] = []
    for row in universe.itertuples(index=False):
        yf_sym = f"{row.Symbol}.NS"
        df = ohlcv_map.get(yf_sym)
        if df is None or df.empty:
            continue
        try:
            stock_last_dates.append(pd.Timestamp(df.index[-1]).date())
        except Exception:
            pass
        # Exit monitor: every stock with data, including ones blocked from buying or already broken down
        if len(df) >= 25:
            try:
                is_mic_row = row.CapTier == "NIFTY MICROCAP 250"
                _c = float(df["Close"].iloc[-1])
                _st3, _ = compute_supertrend_sma(df, period=10, mult=3.0)
                _st4, _ = compute_supertrend_sma(df, period=10, mult=4.0)
                _nat = (_c - min(float(df["Low"].iloc[-10:].min()), _c - 2.0 * float(compute_atr(df, 14).iloc[-1]))) / _c * 100.0
                exit_monitor[row.Symbol] = {
                    "c": round(_c, 2),
                    "h": round(float(df["High"].iloc[-1]), 2),
                    "l": round(float(df["Low"].iloc[-1]), 2),
                    "st3": _st3,
                    "st4": _st4,
                    "dc20": round(float(df["Low"].iloc[-21:-1].min()), 2),
                    "adr": round(float(((df["High"].iloc[-20:] / df["Low"].iloc[-20:]) - 1.0).mean() * 100.0), 2),
                    "ms": round(min(12.0, max(8.0, _nat)), 2),
                    "d": pd.Timestamp(df.index[-1]).date().isoformat(),
                    "b": "M" if is_mic_row else "C",
                }
            except Exception as exc:
                print(f"[WARN] Exit monitor skipped {row.Symbol}: {exc}")
        if row.Symbol in blocked or (not price_bands and has_low_circuit_locks(df)):
            continue
        if len(df) >= 55:
            c_ser = df["Close"].dropna()
            if len(c_ser) >= 55:
                e50_ser = c_ser.ewm(span=50, adjust=False).mean()
                abv50 = float(c_ser.iloc[-1]) > float(e50_ser.iloc[-1])
                abv50_prev = float(c_ser.iloc[-2]) > float(e50_ser.iloc[-2])
                if row.CapTier == "NIFTY MICROCAP 250":
                    micro_total += 1
                    micro_above50 += int(abv50)
                    micro_above50_prev += int(abv50_prev)
                    micro_close_series.append(c_ser.iloc[-120:].pct_change())
                elif row.CapTier != "RECENT IPO":
                    core_total += 1
                    core_above50 += int(abv50)
                    core_above50_prev += int(abv50_prev)
        ipo_info = compute_ipo_lockin_info(row.Symbol, df, equity_listings, now_ist)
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
            ipo_info=ipo_info,
        )
        if metrics:
            if metrics["rs_short_history"]:
                pass  # no 12-month return yet: ranked against the pool, but not part of it
            elif row.CapTier == "NIFTY MICROCAP 250":
                micro_rs_pool.append(metrics["rs_raw"])
            elif row.CapTier != "RECENT IPO":
                core_rs_pool.append(metrics["rs_raw"])
            if row.Symbol not in sector_ok:
                continue
            asm_code = asm_map.get(row.Symbol, "")
            metrics["surveillance_flag"] = "ASM" if asm_code else None
            metrics["surveillance_note"] = asm_code
            analyzed.append(metrics)

    # Auto-Regime Gate (Backtest-Locked: Nifty 500 > 50-EMA + Internal Breadth >= 45% FULL / 35-45% HALF / <35% PAUSE)
    # Fail-closed on missing or stale price data (never default to GREEN when data is absent/stale)
    expected_universe_n = max(int(len(universe)), 1)
    downloaded_n = len(stock_last_dates)
    coverage_pct = round((downloaded_n / expected_universe_n) * 100.0, 1)
    if stock_last_dates:
        last_candle_dt = sorted(stock_last_dates)[len(stock_last_dates) // 2]  # median: one fresh stock cannot hide stale ones
    elif bench_series is not None and len(bench_series.dropna()) > 0:
        last_candle_dt = pd.Timestamp(bench_series.dropna().index[-1]).date()
    else:
        last_candle_dt = None
    # Share of stocks on the main candle date (or newer). A half-updated feed mixes two days and distorts breadth and RS.
    fresh_n = sum(1 for d in stock_last_dates if d >= last_candle_dt)
    fresh_pct = round((fresh_n / downloaded_n) * 100.0, 1) if downloaded_n else 0.0
    bench_dt = pd.Timestamp(bench_series.dropna().index[-1]).date() if bench_series is not None and len(bench_series.dropna()) else None
    bench_behind = bool(bench_dt and last_candle_dt and bench_dt < last_candle_dt)
    last_candle_date_str = last_candle_dt.isoformat() if last_candle_dt else None
    data_age_days = (now_ist.date() - last_candle_dt).days if last_candle_dt else None
    coverage_ok = coverage_pct >= 75.0
    data_stale = bool((data_age_days is None) or (data_age_days > 4) or (downloaded_n > 0 and fresh_pct < 90.0))

    bench_data_ok = False
    bench_above_ema50 = False
    bench_above_ema50_prev = False
    bench_dist_ema50_pct = 0.0
    if bench_series is not None and len(bench_series.dropna()) >= 55:
        b_ser = bench_series.dropna()
        b_ema50_ser = b_ser.ewm(span=50, adjust=False).mean()
        b_last = float(b_ser.iloc[-1])
        b_ema50 = float(b_ema50_ser.iloc[-1])
        bench_above_ema50 = b_last > b_ema50
        bench_above_ema50_prev = float(b_ser.iloc[-2]) > float(b_ema50_ser.iloc[-2])
        bench_dist_ema50_pct = round(((b_last / b_ema50) - 1.0) * 100.0, 2) if b_ema50 > 0 else 0.0
        bench_data_ok = True

    core_data_ok = bench_data_ok and core_total > 0 and coverage_ok
    core_breadth_pct = round((core_above50 / core_total) * 100.0, 1) if core_total else 0.0
    core_breadth_prev_pct = round((core_above50_prev / core_total) * 100.0, 1) if core_total else 0.0
    micro_breadth_pct = round((micro_above50 / micro_total) * 100.0, 1) if micro_total else 0.0
    micro_breadth_prev_pct = round((micro_above50_prev / micro_total) * 100.0, 1) if micro_total else 0.0

    def _auto_gate(above_ema: bool, br_pct: float) -> tuple[str, str, float]:
        if (not above_ema) or br_pct < 35.0:
            return "RED", "PAUSE", 0.0
        if br_pct < 45.0:
            return "YELLOW", "HALF", 0.5
        return "GREEN", "FULL", 1.0

    if not core_data_ok:
        core_regime, core_breadth_mode, core_mult = "NO_DATA", "NO_DATA", 0.0
        core_regime_confirmed, core_regime_day = False, 0
    elif data_stale:
        core_regime, core_breadth_mode, core_mult = "RED", "STALE_DATA", 0.0
        core_regime_confirmed, core_regime_day = False, 0
        print(f"[WARN] Price data is STALE (last candle {last_candle_date_str}, {data_age_days}d old) — forcing RED / 0.0x!")
    else:
        core_regime, core_breadth_mode, core_mult = _auto_gate(bench_above_ema50, core_breadth_pct)
        core_regime_prev, _, _ = _auto_gate(bench_above_ema50_prev, core_breadth_prev_pct)
        core_regime_confirmed = (core_regime != "RED") and (core_regime_prev != "RED")
        core_regime_day = 0 if core_regime == "RED" else (2 if core_regime_confirmed else 1)

    micro_idx_data_ok = False
    micro_idx_above_ema50 = False
    micro_idx_above_ema50_prev = False
    if len(micro_close_series) >= 30:
        try:
            m_ret_df = pd.concat(micro_close_series, axis=1)
            m_ew_ret = m_ret_df.mean(axis=1).fillna(0.0)
            m_ew_idx = (1.0 + m_ew_ret).cumprod() * 100.0
            if len(m_ew_idx) >= 55:
                m_ew_ema50 = m_ew_idx.ewm(span=50, adjust=False).mean()
                micro_idx_above_ema50 = float(m_ew_idx.iloc[-1]) > float(m_ew_ema50.iloc[-1])
                micro_idx_above_ema50_prev = float(m_ew_idx.iloc[-2]) > float(m_ew_ema50.iloc[-2])
                micro_idx_data_ok = True
        except Exception:
            pass

    micro_data_ok = bench_data_ok and micro_total > 0 and micro_idx_data_ok and coverage_ok
    if not micro_data_ok:
        micro_regime, micro_breadth_mode, micro_mult = "NO_DATA", "NO_DATA", 0.0
        micro_regime_confirmed, micro_regime_day = False, 0
    elif data_stale:
        micro_regime, micro_breadth_mode, micro_mult = "RED", "STALE_DATA", 0.0
        micro_regime_confirmed, micro_regime_day = False, 0
    else:
        micro_regime, micro_breadth_mode, micro_mult = _auto_gate(bench_above_ema50 and micro_idx_above_ema50, micro_breadth_pct)
        micro_regime_prev, _, _ = _auto_gate(bench_above_ema50_prev and micro_idx_above_ema50_prev, micro_breadth_prev_pct)
        micro_regime_confirmed = (micro_regime != "RED") and (micro_regime_prev != "RED")
        micro_regime_day = 0 if micro_regime == "RED" else (2 if micro_regime_confirmed else 1)

    auto_regime = core_regime
    auto_size_mult = core_mult
    core_conf_lbl = "CONFIRMED (Day 2+)" if core_regime_confirmed else ("DAY 1 UNCONFIRMED" if core_regime != "RED" else "RED")
    micro_conf_lbl = "CONFIRMED (Day 2+)" if micro_regime_confirmed else ("DAY 1 UNCONFIRMED" if micro_regime != "RED" else "RED")
    print(
        f"[INFO] Auto Regime Gate: {auto_regime} [{core_conf_lbl}] ({core_breadth_mode} {auto_size_mult}x) | "
        f"Nifty500 vs 50EMA: {bench_dist_ema50_pct:+.2f}% | "
        f"Core Breadth: {core_breadth_pct:.1f}% (prev {core_breadth_prev_pct:.1f}%) | "
        f"Micro Breadth: {micro_breadth_pct:.1f}% (prev {micro_breadth_prev_pct:.1f}%, {micro_regime} [{micro_conf_lbl}])"
    )

    breakout_ready, ema_pullback, pocket_pivots, extended = classify_and_enrich(
        analyzed,
        tradepulse_url=args.tradepulse_url,
        size_multiplier=auto_size_mult,
        leading_sectors=leading_sectors,
        regime=auto_regime,
        fetch_fundamentals=not args.skip_fundamentals,
        core_rs_pool=core_rs_pool,
        micro_rs_pool=micro_rs_pool,
        micro_size_multiplier=micro_mult,
        micro_regime=micro_regime,
        nse_result_dates=result_dates,
        price_mismatch=price_wrong,
    )

    actionable = sorted(
        breakout_ready + pocket_pivots + ema_pullback,
        key=setup_rank_key,
        reverse=True,
    )
    unified_setups = actionable + extended

    new_rules = build_new_rules_list(analyzed, unified_setups, price_wrong)

    # Calm Momentum 20 remembers its paper holdings in the previous setups.json
    prev_calm = None
    try:
        if args.output.exists():
            prev_calm = json.loads(args.output.read_text(encoding="utf-8")).get("calm_momentum")
    except Exception as exc:
        print(f"[WARN] Previous setups.json unreadable, Calm Momentum 20 starts from the last month end: {exc}")
    calm = prev_calm
    try:
        calm_info = {
            row.Symbol: {"company": str(getattr(row, "_1", row.Symbol)), "industry": str(row.Industry), "ok": row.Symbol not in blocked}
            for row in universe.itertuples(index=False) if row.CapTier != "MONITOR ONLY"
        }
        calm = calm_momentum(ohlcv_map, calm_info, prev_calm, data_ok=coverage_ok and not data_stale)
    except Exception as exc:
        print(f"[WARN] Calm Momentum 20 skipped: {exc}")
    if calm:
        print(f"[INFO] Calm Momentum 20: {len(calm['holdings'])} paper holdings from the {calm['list_date']} list; New rules tags: {len(new_rules)}")

    payload = {
        "generated_at_ist": now_ist.isoformat(timespec="seconds"),
        "scan_date_ist": now_ist.strftime("%Y-%m-%d"),
        "last_candle_date": last_candle_date_str,
        "data_age_days": data_age_days,
        "data_stale": data_stale,
        "data_coverage_pct": coverage_pct,
        "data_fresh_pct": fresh_pct,
        "candle_is_today": bool(last_candle_dt == now_ist.date()),
        "benchmark_behind": bench_behind,
        "benchmark_source": bench_source,
        "nse_price_check": price_check,
        "nse_results_calendar": None if result_dates is None else len(result_dates),
        "exit_monitor": exit_monitor,
        "market_regime": {
            "status": auto_regime,
            "score": tracker_ctx["regime_score"],
            "size_multiplier": auto_size_mult,
            "action_mode": (
                "NO_DATA_DO_NOT_TRADE"
                if auto_regime == "NO_DATA"
                else (
                    "STALE_DATA_DO_NOT_TRADE"
                    if data_stale
                    else (
                        "FULL_SIZE"
                        if auto_regime == "GREEN"
                        else ("HALF_SIZE" if auto_regime == "YELLOW" else "WATCHLIST_ONLY")
                    )
                )
            ),
            "regime_source": "AUTO_NIFTY500_EMA50_BREADTH",
            "bench_above_ema50": bench_above_ema50,
            "bench_dist_ema50_pct": bench_dist_ema50_pct,
            "core_regime": core_regime,
            "micro_regime": micro_regime,
            "core_breadth_pct": core_breadth_pct,
            "micro_breadth_pct": micro_breadth_pct,
            "core_breadth_mode": core_breadth_mode,
            "micro_breadth_mode": micro_breadth_mode,
            "core_breadth_prev_pct": core_breadth_prev_pct,
            "micro_breadth_prev_pct": micro_breadth_prev_pct,
            "core_regime_confirmed": core_regime_confirmed,
            "core_regime_day": core_regime_day,
            "micro_regime_confirmed": micro_regime_confirmed,
            "micro_regime_day": micro_regime_day,
        },
        "leading_sectors": leading_sectors,
        "summary": {
            "universe_scanned": int(len(universe)),
            "uptrend_qualified": len(analyzed),
            "breakout_ready_count": len(breakout_ready),
            "pocket_pivot_count": len(pocket_pivots),
            "ema_pullback_count": len(ema_pullback),
            "extended_count": len(extended),
            "trader_counts": {
                "minervini": sum(1 for s in actionable if any(m["key"] == "minervini" for m in s.get("trader_matches", []))),
                "oneil": sum(1 for s in actionable if any(m["key"] == "oneil" for m in s.get("trader_matches", []))),
                "darvas": sum(1 for s in actionable if any(m["key"] == "darvas" for m in s.get("trader_matches", []))),
                "qullamaggie": sum(1 for s in actionable if any(m["key"] == "qullamaggie" for m in s.get("trader_matches", []))),
            },
        },
        "new_rules": new_rules,
        "calm_momentum": calm,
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