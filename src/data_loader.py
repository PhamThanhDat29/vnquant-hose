from __future__ import annotations

import io
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import BinaryIO, Optional, Union

import pandas as pd
import requests

VNDIRECT_URL = "https://dchart-api.vndirect.com.vn/dchart/history"
VN_TZ = "Asia/Ho_Chi_Minh"
INDEX_SYMBOLS = {"VNINDEX", "VN30", "HNXINDEX", "UPCOM", "HNX30"}
REQUIRED_COLUMNS = ["date", "open", "high", "low", "close", "volume"]

DEFAULT_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/131.0.0.0 Safari/537.36"
    ),
    "Accept": "application/json, text/plain, */*",
    "Referer": "https://dchart.vndirect.com.vn/",
    "Origin": "https://dchart.vndirect.com.vn",
}


class DataLoaderError(RuntimeError):
    """Raised when market data cannot be fetched or parsed."""


def is_index_symbol(symbol: str) -> bool:
    """Return True if the ticker represents a market index rather than an equity."""
    return symbol.strip().upper() in INDEX_SYMBOLS


def _ensure_vn_dates(series: pd.Series) -> pd.Series:
    dt = pd.to_datetime(series, errors="coerce")
    if dt.dt.tz is None:
        dt = dt.dt.tz_localize(VN_TZ)
    else:
        dt = dt.dt.tz_convert(VN_TZ)
    return dt


def fetch_vndirect_history(
    symbol: str,
    resolution: str = "D",
    from_ts: Optional[int] = None,
    to_ts: Optional[int] = None,
    retries: int = 3,
    timeout: int = 15,
    session: Optional[requests.Session] = None,
) -> pd.DataFrame:
    """Fetch OHLCV history from VNDirect Chart API and normalize to VND & Asia/Ho_Chi_Minh."""
    sym = symbol.strip().upper()
    if not sym:
        raise ValueError("Symbol must not be empty.")

    if from_ts is None:
        from_ts = int(datetime(2015, 1, 1, tzinfo=timezone.utc).timestamp())
    if to_ts is None:
        to_ts = int(time.time()) + 86400

    params = {
        "resolution": resolution,
        "symbol": sym,
        "from": int(from_ts),
        "to": int(to_ts),
    }

    http = session or requests
    last_exc: Optional[Exception] = None
    payload: Optional[dict] = None

    for attempt in range(1, max(1, retries) + 1):
        try:
            resp = http.get(
                VNDIRECT_URL,
                params=params,
                headers=DEFAULT_HEADERS,
                timeout=timeout,
            )
            resp.raise_for_status()
            payload = resp.json()
            if payload.get("s") != "ok":
                raise DataLoaderError(
                    f"VNDirect API status={payload.get('s')!r} for {sym}"
                )
            break
        except Exception as exc:
            last_exc = exc
            if attempt < retries:
                time.sleep(0.8 * attempt)
    else:
        raise DataLoaderError(
            f"Failed to fetch VNDirect history for {sym} after {retries} attempts: {last_exc}"
        )

    assert payload is not None
    timestamps = payload.get("t") or []
    if not timestamps:
        raise DataLoaderError(f"Empty bar list returned for {sym}.")

    multiplier = 1.0 if is_index_symbol(sym) else 1000.0
    dates = pd.to_datetime(timestamps, unit="s", utc=True).tz_convert(VN_TZ)
    if resolution.upper() in {"D", "W", "M"}:
        dates = dates.normalize()

    df = pd.DataFrame(
        {
            "date": dates,
            "open": pd.to_numeric(payload["o"], errors="coerce") * multiplier,
            "high": pd.to_numeric(payload["h"], errors="coerce") * multiplier,
            "low": pd.to_numeric(payload["l"], errors="coerce") * multiplier,
            "close": pd.to_numeric(payload["c"], errors="coerce") * multiplier,
            "volume": pd.to_numeric(payload["v"], errors="coerce"),
        }
    )

    df = df.dropna(subset=REQUIRED_COLUMNS)
    df = df.drop_duplicates(subset=["date"], keep="last")
    df = df.sort_values("date").reset_index(drop=True)
    return df[REQUIRED_COLUMNS]


def resample_ohlcv(df: pd.DataFrame, resolution: str = "D") -> pd.DataFrame:
    """Resample Daily OHLCV DataFrame to Daily ('D'), Weekly ('W'), or Monthly ('M') bars."""
    res = (resolution or "D").strip().upper()
    ordered = df.sort_values("date").reset_index(drop=True)
    if res == "D" or ordered.empty:
        return ordered[REQUIRED_COLUMNS]

    if res not in {"W", "M"}:
        raise ValueError(f"Khung thời gian không hợp lệ: {resolution!r}. Chỉ hỗ trợ D, W, M.")

    naive = pd.to_datetime(ordered["date"]).dt.tz_localize(None)
    period_code = "W-SUN" if res == "W" else "M"
    period_key = naive.dt.to_period(period_code)

    grouped = (
        ordered.assign(_period=period_key)
        .groupby("_period", sort=True, as_index=False)
        .agg(
            date=("date", "last"),
            open=("open", "first"),
            high=("high", "max"),
            low=("low", "min"),
            close=("close", "last"),
            volume=("volume", "sum"),
        )
    )
    grouped = grouped.dropna(subset=REQUIRED_COLUMNS).sort_values("date").reset_index(drop=True)
    return grouped[REQUIRED_COLUMNS]


def load_data(
    symbol: str,
    resolution: str = "D",
    force_refresh: bool = False,
    cache_dir: Union[str, Path] = "data_cache",
    from_ts: Optional[int] = None,
    to_ts: Optional[int] = None,
) -> pd.DataFrame:
    """Load Daily OHLCV from Parquet cache (or VNDirect API) and resample to D/W/M."""
    sym = symbol.strip().upper()
    res = (resolution or "D").strip().upper()
    cache_path = Path(cache_dir)
    cache_path.mkdir(parents=True, exist_ok=True)
    daily_parquet = cache_path / f"{sym}_D.parquet"

    if not force_refresh and daily_parquet.exists():
        daily_df = pd.read_parquet(daily_parquet)
        daily_df["date"] = _ensure_vn_dates(daily_df["date"])
        daily_df = daily_df.sort_values("date").reset_index(drop=True)[REQUIRED_COLUMNS]
    else:
        daily_df = fetch_vndirect_history(
            symbol=sym,
            resolution="D",
            from_ts=from_ts,
            to_ts=to_ts,
        )
        daily_df.to_parquet(daily_parquet, index=False)

    return resample_ohlcv(daily_df, res)


def load_csv(source: Union[str, Path, bytes, BinaryIO]) -> pd.DataFrame:
    """Load offline OHLCV CSV file into standardized 6-column Asia/Ho_Chi_Minh DataFrame."""
    if isinstance(source, (str, Path)):
        raw_df = pd.read_csv(source)
    elif isinstance(source, bytes):
        raw_df = pd.read_csv(io.BytesIO(source))
    else:
        raw_df = pd.read_csv(source)

    col_map = {c.strip().lower(): c for c in raw_df.columns}
    missing = [c for c in REQUIRED_COLUMNS if c not in col_map]
    if missing:
        raise ValueError(f"CSV thiếu cột bắt buộc: {', '.join(missing)}")

    df = pd.DataFrame(
        {
            "date": _ensure_vn_dates(raw_df[col_map["date"]]),
            "open": pd.to_numeric(raw_df[col_map["open"]], errors="coerce"),
            "high": pd.to_numeric(raw_df[col_map["high"]], errors="coerce"),
            "low": pd.to_numeric(raw_df[col_map["low"]], errors="coerce"),
            "close": pd.to_numeric(raw_df[col_map["close"]], errors="coerce"),
            "volume": pd.to_numeric(raw_df[col_map["volume"]], errors="coerce"),
        }
    )
    df = df.dropna(subset=REQUIRED_COLUMNS)
    df = df.drop_duplicates(subset=["date"], keep="last")
    df = df.sort_values("date").reset_index(drop=True)
    if df.empty:
        raise ValueError("CSV không có dòng dữ liệu hợp lệ.")
    return df[REQUIRED_COLUMNS]


def read_watchlist(path: Union[str, Path] = "watchlist.txt") -> list[str]:
    """Read ticker symbols from watchlist file, ignoring blank lines and comments."""
    p = Path(path)
    if not p.exists():
        return ["VNINDEX", "FPT", "VCB", "HPG", "MWG", "SSI", "TCB"]
    symbols: list[str] = []
    for line in p.read_text(encoding="utf-8").splitlines():
        sym = line.strip().upper()
        if sym and not sym.startswith("#") and sym not in symbols:
            symbols.append(sym)
    return symbols


def get_latest_date_str(df: pd.DataFrame) -> str:
    """Return latest YYYY-MM-DD date string from DataFrame."""
    if df.empty:
        return ""
    return pd.Timestamp(df["date"].iloc[-1]).strftime("%Y-%m-%d")


DEFAULT_VN100_UNIVERSE: list[str] = [
    "ACB", "ANV", "BCG", "BCM", "BID", "BMP", "BSI", "BVH", "BWE", "CII",
    "CMG", "CTD", "CTG", "CTR", "CTS", "DBC", "DCM", "DGC", "DGW", "DIG",
    "DPM", "DSE", "DXG", "DXS", "EIB", "EVF", "FPT", "FRT", "FTS", "GAS",
    "GEE", "GEX", "GMD", "GVR", "HAG", "HCM", "HDB", "HDC", "HDG", "HHV",
    "HPG", "HSG", "HT1", "KBC", "KDC", "KDH", "KOS", "LPB", "MBB", "MSB",
    "MSN", "MWG", "NAB", "NKG", "NLG", "NT2", "NVL", "OCB", "ORS", "PAN",
    "PC1", "PDR", "PHR", "PLX", "PNJ", "POW", "PPC", "PTB", "PVD", "PVT",
    "REE", "SAB", "SBT", "SCS", "SHB", "SIP", "SJS", "SSB", "SSI", "STB",
    "SZC", "TCB", "TCH", "TCM", "TLG", "TPB", "VCB", "VCG", "VCI", "VGC",
    "VHC", "VHM", "VIB", "VIC", "VIX", "VJC", "VND", "VNM", "VPB", "VTP",
]


def fetch_vn100_symbols(
    cache_dir: Union[str, Path] = "data_cache",
    force_refresh: bool = False,
) -> list[str]:
    """Fetch official 100-stock VN100 basket (24h cache + deterministic fallback)."""
    cache_path = Path(cache_dir)
    cache_path.mkdir(parents=True, exist_ok=True)
    cache_file = cache_path / "vn100_symbols.json"

    if not force_refresh and cache_file.exists():
        if (time.time() - cache_file.stat().st_mtime) < 86_400:
            try:
                cached = json.loads(cache_file.read_text(encoding="utf-8"))
                cleaned = sorted(
                    {str(s).strip().upper() for s in cached if str(s).strip() and not is_index_symbol(str(s))}
                )
                if len(cleaned) >= 90:
                    return cleaned
            except Exception:
                pass

    headers = {"User-Agent": "Mozilla/5.0", "Accept": "application/json"}
    symbols: list[str] = []
    for url, parser in (
        ("https://bgapidatafeed.vps.com.vn/getlistckindex/VN100", lambda d: d if isinstance(d, list) else []),
        (
            "https://iboard-query.ssi.com.vn/stock/group/VN100",
            lambda d: [x.get("stockSymbol", "") for x in (d.get("data") or [])] if isinstance(d, dict) else [],
        ),
    ):
        try:
            resp = requests.get(url, headers=headers, timeout=8)
            if resp.ok:
                raw_list = parser(resp.json())
                cleaned = sorted(
                    {str(s).strip().upper() for s in raw_list if str(s).strip() and not is_index_symbol(str(s))}
                )
                if len(cleaned) >= 90:
                    symbols = cleaned
                    break
        except Exception:
            continue

    if not symbols:
        symbols = list(DEFAULT_VN100_UNIVERSE)
    else:
        try:
            cache_file.write_text(json.dumps(symbols), encoding="utf-8")
        except Exception:
            pass
    return symbols


def load_latest_ohlcv(
    symbol: str,
    cache_dir: Union[str, Path] = "data_cache",
    force_refresh: bool = False,
) -> pd.DataFrame:
    """Load daily OHLCV DataFrame, auto-refreshing stale cache on weekdays if needed."""
    sym = symbol.strip().upper()
    df = load_data(symbol=sym, resolution="D", force_refresh=force_refresh, cache_dir=cache_dir)
    return df.sort_values("date").reset_index(drop=True)
