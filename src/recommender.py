from __future__ import annotations

import json
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Callable, Optional, Union

import pandas as pd
import requests

from src.data_loader import is_index_symbol, load_data, read_watchlist, resample_ohlcv
from src.engine import BacktestConfig, BacktestEngine
from src.macro_market import (
    compute_symbol_macro_adjustment,
    fetch_symbol_live_news,
    get_symbol_sector_info,
)
from src.optimizer import STRATEGY_LABELS
from src.strategies import get_strategy

DEFAULT_VN100_UNIVERSE: list[str] = [
    "ACB", "ANV", "BCM", "BID", "BMP", "BSI", "BVH", "BWE", "CII", "CMG",
    "CTD", "CTG", "CTR", "CTS", "DBC", "DCM", "DGC", "DGW", "DIG", "DPM",
    "DSE", "DXG", "DXS", "EIB", "EVF", "FPT", "FRT", "FTS", "GAS", "GEE",
    "GEX", "GMD", "GVR", "HAG", "HCM", "HDB", "HDC", "HDG", "HHV", "HPG",
    "HSG", "HT1", "IMP", "KBC", "KDC", "KDH", "KOS", "LPB", "MBB", "MSB",
    "MSN", "MWG", "NAB", "NKG", "NLG", "NT2", "OCB", "PAN", "PC1", "PDR",
    "PHR", "PLX", "PNJ", "POW", "PPC", "PTB", "PVD", "PVT", "REE", "SAB",
    "SBT", "SCS", "SHB", "SIP", "SJS", "SSB", "SSI", "STB", "SZC", "TCB",
    "TCH", "TLG", "TPB", "VCB", "VCG", "VCI", "VGC", "VHC", "VHM", "VIB",
    "VIC", "VIX", "VJC", "VND", "VNM", "VPB", "VPI", "VRE", "VSC", "VTP",
]
DEFAULT_HOSE_UNIVERSE = DEFAULT_VN100_UNIVERSE

HORIZON_SPECS: dict[str, dict[str, Any]] = {
    "short": {
        "label": "Ngắn hạn (3 tháng)",
        "resolution": "D",
        "lookback_days": 95,
        "warmup_bars": 220,
        "description": "Khung Ngày (~3 tháng gần nhất) • Quét tối ưu 12 chiến lược xung lực ngắn & đảo chiều trên toàn bộ 100 mã rổ VN100 (HOSE).",
        "grid": [
            ("ema_cross", {"fast": 5, "slow": 21}, "EMA 5/21"),
            ("ema_cross", {"fast": 9, "slow": 21}, "EMA 9/21"),
            ("supertrend", {"atrPeriod": 7, "multiplier": 2.0}, "SuperTrend(7, 2.0×ATR)"),
            ("supertrend", {"atrPeriod": 10, "multiplier": 2.5}, "SuperTrend(10, 2.5×ATR)"),
            ("rsi", {"period": 14, "oversold": 30, "overbought": 70}, "RSI(14) 30/70"),
            ("stochastic", {"kPeriod": 14, "dPeriod": 3, "oversold": 20, "overbought": 80}, "Stoch(14,3) 20/80"),
            ("mfi", {"period": 14, "oversold": 20, "overbought": 80}, "MFI(14) 20/80"),
            ("cci", {"period": 20, "buyLevel": -100, "sellLevel": 100}, "CCI(20) -100/100"),
            ("bb_rsi", {"bbPeriod": 20, "bbStd": 2.0, "rsiPeriod": 14, "rsiBuy": 35, "rsiSell": 70}, "BB(20,2.0σ) + RSI 35/70"),
            ("donchian", {"entryPeriod": 10, "exitPeriod": 5}, "DC 10/5"),
            ("donchian", {"entryPeriod": 20, "exitPeriod": 10}, "DC 20/10"),
            ("macd_trend", {"fast": 8, "slow": 17, "signal": 9, "trendPeriod": 50}, "MACD(8,17,9) + EMA50"),
        ],
    },
    "medium": {
        "label": "Trung hạn (1 năm)",
        "resolution": "D",
        "lookback_days": 365,
        "warmup_bars": 260,
        "description": "Khung Ngày (1 năm gần nhất) • Quét tối ưu 12 chiến lược bám sóng, lọc xu hướng & pullback trên toàn bộ 100 mã rổ VN100 (HOSE).",
        "grid": [
            ("sma", {"fast": 10, "slow": 30}, "SMA 10/30"),
            ("sma", {"fast": 20, "slow": 50}, "SMA 20/50"),
            ("ema_cross", {"fast": 9, "slow": 50}, "EMA 9/50"),
            ("supertrend", {"atrPeriod": 10, "multiplier": 2.5}, "SuperTrend(10, 2.5×ATR)"),
            ("supertrend", {"atrPeriod": 14, "multiplier": 3.0}, "SuperTrend(14, 3.0×ATR)"),
            ("ichimoku", {"tenkan": 9, "kijun": 26, "senkouB": 52}, "Ichimoku 9/26/52"),
            ("adx_dmi", {"period": 14, "adxThreshold": 25}, "ADX(14) ≥ 25"),
            ("donchian", {"entryPeriod": 20, "exitPeriod": 10}, "DC 20/10"),
            ("trend_pullback", {"trendPeriod": 100, "rsiPeriod": 5, "rsiBuy": 30, "exitMaPeriod": 10}, "SMA100 + RSI(5)≤30 / Exit10"),
            ("bb_rsi", {"bbPeriod": 20, "bbStd": 2.0, "rsiPeriod": 14, "rsiBuy": 35, "rsiSell": 70}, "BB(20,2.0σ) + RSI 35/70"),
            ("macd_trend", {"fast": 12, "slow": 26, "signal": 9, "trendPeriod": 50}, "MACD(12,26,9) + EMA50"),
            ("obv_trend", {"obvMaPeriod": 20, "priceMaPeriod": 20}, "OBV(20) + EMA(20)"),
        ],
    },
    "long": {
        "label": "Dài hạn (3 năm)",
        "resolution": "W",
        "lookback_days": 1095,
        "warmup_bars": 150,
        "description": "Khung Tuần (3 năm gần nhất) • Quét tối ưu 12 chiến lược xu hướng lớn trên toàn bộ 100 mã rổ VN100 (HOSE).",
        "grid": [
            ("sma", {"fast": 5, "slow": 20}, "SMA 5/20"),
            ("sma", {"fast": 10, "slow": 30}, "SMA 10/30"),
            ("ema_cross", {"fast": 5, "slow": 21}, "EMA 5/21"),
            ("ema_cross", {"fast": 12, "slow": 50}, "EMA 12/50"),
            ("supertrend", {"atrPeriod": 7, "multiplier": 2.0}, "SuperTrend(7, 2.0×ATR)"),
            ("supertrend", {"atrPeriod": 10, "multiplier": 2.5}, "SuperTrend(10, 2.5×ATR)"),
            ("ichimoku", {"tenkan": 9, "kijun": 26, "senkouB": 52}, "Ichimoku 9/26/52"),
            ("ichimoku", {"tenkan": 6, "kijun": 18, "senkouB": 36}, "Ichimoku 6/18/36"),
            ("donchian", {"entryPeriod": 10, "exitPeriod": 5}, "DC 10/5"),
            ("donchian", {"entryPeriod": 20, "exitPeriod": 10}, "DC 20/10"),
            ("adx_dmi", {"period": 14, "adxThreshold": 25}, "ADX(14) ≥ 25"),
            ("macd_trend", {"fast": 12, "slow": 26, "signal": 9, "trendPeriod": 50}, "MACD(12,26,9) + EMA50"),
        ],
    },
    "5y": {
        "label": "5 năm",
        "resolution": "W",
        "lookback_days": 1825,
        "warmup_bars": 150,
        "description": "Khung Tuần (5 năm gần nhất) • Kết hợp kiểm chứng mô hình đa chu kỳ, OOS, dòng tiền & vĩ mô trên toàn bộ 100 mã VN100.",
        "grid": [
            ("sma", {"fast": 5, "slow": 20}, "SMA 5/20"),
            ("sma", {"fast": 10, "slow": 30}, "SMA 10/30"),
            ("ema_cross", {"fast": 5, "slow": 21}, "EMA 5/21"),
            ("ema_cross", {"fast": 12, "slow": 50}, "EMA 12/50"),
            ("supertrend", {"atrPeriod": 7, "multiplier": 2.0}, "SuperTrend(7, 2.0×ATR)"),
            ("supertrend", {"atrPeriod": 10, "multiplier": 2.5}, "SuperTrend(10, 2.5×ATR)"),
            ("ichimoku", {"tenkan": 9, "kijun": 26, "senkouB": 52}, "Ichimoku 9/26/52"),
            ("ichimoku", {"tenkan": 6, "kijun": 18, "senkouB": 36}, "Ichimoku 6/18/36"),
            ("donchian", {"entryPeriod": 10, "exitPeriod": 5}, "DC 10/5"),
            ("donchian", {"entryPeriod": 20, "exitPeriod": 10}, "DC 20/10"),
            ("adx_dmi", {"period": 14, "adxThreshold": 25}, "ADX(14) ≥ 25"),
            ("macd_trend", {"fast": 12, "slow": 26, "signal": 9, "trendPeriod": 50}, "MACD(12,26,9) + EMA50"),
        ],
    },
    "7y": {
        "label": "7 năm",
        "resolution": "W",
        "lookback_days": 2555,
        "warmup_bars": 150,
        "description": "Khung Tuần (7 năm gần nhất) • Kiểm chứng hiệu quả bền vững qua nhiều chu kỳ tăng/giảm trên toàn bộ 100 mã VN100.",
        "grid": [
            ("sma", {"fast": 5, "slow": 20}, "SMA 5/20"),
            ("sma", {"fast": 10, "slow": 30}, "SMA 10/30"),
            ("ema_cross", {"fast": 5, "slow": 21}, "EMA 5/21"),
            ("ema_cross", {"fast": 12, "slow": 50}, "EMA 12/50"),
            ("supertrend", {"atrPeriod": 7, "multiplier": 2.0}, "SuperTrend(7, 2.0×ATR)"),
            ("supertrend", {"atrPeriod": 10, "multiplier": 2.5}, "SuperTrend(10, 2.5×ATR)"),
            ("ichimoku", {"tenkan": 9, "kijun": 26, "senkouB": 52}, "Ichimoku 9/26/52"),
            ("ichimoku", {"tenkan": 6, "kijun": 18, "senkouB": 36}, "Ichimoku 6/18/36"),
            ("donchian", {"entryPeriod": 10, "exitPeriod": 5}, "DC 10/5"),
            ("donchian", {"entryPeriod": 20, "exitPeriod": 10}, "DC 20/10"),
            ("adx_dmi", {"period": 14, "adxThreshold": 25}, "ADX(14) ≥ 25"),
            ("macd_trend", {"fast": 12, "slow": 26, "signal": 9, "trendPeriod": 50}, "MACD(12,26,9) + EMA50"),
        ],
    },
    "10y": {
        "label": "10 năm",
        "resolution": "W",
        "lookback_days": 3650,
        "warmup_bars": 104,
        "description": "Khung Tuần (10 năm gần nhất) • Đánh giá sức bền dài hạn xuyên suốt 1 thập kỷ trên toàn bộ 100 mã VN100.",
        "grid": [
            ("sma", {"fast": 5, "slow": 20}, "SMA 5/20"),
            ("sma", {"fast": 10, "slow": 30}, "SMA 10/30"),
            ("ema_cross", {"fast": 5, "slow": 21}, "EMA 5/21"),
            ("ema_cross", {"fast": 12, "slow": 50}, "EMA 12/50"),
            ("supertrend", {"atrPeriod": 7, "multiplier": 2.0}, "SuperTrend(7, 2.0×ATR)"),
            ("supertrend", {"atrPeriod": 10, "multiplier": 2.5}, "SuperTrend(10, 2.5×ATR)"),
            ("ichimoku", {"tenkan": 9, "kijun": 26, "senkouB": 52}, "Ichimoku 9/26/52"),
            ("ichimoku", {"tenkan": 6, "kijun": 18, "senkouB": 36}, "Ichimoku 6/18/36"),
            ("donchian", {"entryPeriod": 10, "exitPeriod": 5}, "DC 10/5"),
            ("donchian", {"entryPeriod": 20, "exitPeriod": 10}, "DC 20/10"),
            ("adx_dmi", {"period": 14, "adxThreshold": 25}, "ADX(14) ≥ 25"),
            ("macd_trend", {"fast": 12, "slow": 26, "signal": 9, "trendPeriod": 50}, "MACD(12,26,9) + EMA50"),
        ],
    },
}


def fetch_vn100_symbols(
    cache_dir: Union[str, Path] = "data_cache", force_refresh: bool = False
) -> list[str]:
    """Fetch official 100-stock VN100 basket (with 24h file cache & deterministic fallback)."""
    cache_path = Path(cache_dir)
    cache_path.mkdir(parents=True, exist_ok=True)
    cache_file = cache_path / "vn100_symbols.json"

    if not force_refresh and cache_file.exists():
        age_sec = time.time() - cache_file.stat().st_mtime
        if age_sec < 86_400:
            try:
                cached = json.loads(cache_file.read_text(encoding="utf-8"))
                cleaned = sorted(
                    {
                        str(s).strip().upper()
                        for s in cached
                        if str(s).strip() and not is_index_symbol(str(s))
                    }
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
                    {
                        str(s).strip().upper()
                        for s in raw_list
                        if str(s).strip() and not is_index_symbol(str(s))
                    }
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


def build_stock_universe(
    watchlist_path: Union[str, Path] = "watchlist.txt",
    cache_dir: Union[str, Path] = "data_cache",
    force_refresh: bool = False,
) -> list[str]:
    """Merge official VN100 constituents with any extra non-index symbols in watchlist.txt."""
    vn100 = fetch_vn100_symbols(cache_dir=cache_dir, force_refresh=force_refresh)
    wl = read_watchlist(watchlist_path) if Path(watchlist_path).exists() else []
    merged: list[str] = []
    seen: set[str] = set()
    for sym in [*vn100, *wl]:
        clean = sym.strip().upper()
        if not clean or is_index_symbol(clean) or clean in seen:
            continue
        seen.add(clean)
        merged.append(clean)
    return merged


def _round_hose_tick(price: float) -> float:
    """Round price to standard HOSE tick increment (10 / 50 / 100 VND)."""
    px = float(price)
    if px <= 0.0:
        return 0.0
    step = 10.0 if px < 10_000.0 else (50.0 if px < 50_000.0 else 100.0)
    return round(round(px / step) * step, 2)


def evaluate_stock_for_horizon(
    symbol: str,
    daily_df: pd.DataFrame,
    horizon: str,
    config: Optional[BacktestConfig] = None,
) -> Optional[dict[str, Any]]:
    """Optimize a single stock across curated strategies for the requested horizon."""
    h_key = horizon.strip().lower()
    if h_key not in HORIZON_SPECS:
        raise ValueError(f"Khung thời gian đề xuất không hợp lệ: {horizon!r}")
    if daily_df is None or daily_df.empty or is_index_symbol(symbol):
        return None

    spec = HORIZON_SPECS[h_key]
    res_code = spec["resolution"]
    daily_ordered = (
        daily_df.reset_index(drop=True)
        if daily_df["date"].is_monotonic_increasing
        else daily_df.sort_values("date").reset_index(drop=True)
    )
    if len(daily_ordered) < 20:
        return None

    latest_close = float(daily_ordered["close"].iloc[-1])
    prev_close = float(daily_ordered["close"].iloc[-2]) if len(daily_ordered) >= 2 else latest_close
    day_chg_pct = ((latest_close - prev_close) / prev_close) * 100.0 if prev_close > 0 else 0.0
    latest_date = pd.Timestamp(daily_ordered["date"].iloc[-1]).strftime("%Y-%m-%d")

    d_high = daily_ordered["high"].astype(float)
    d_low = daily_ordered["low"].astype(float)
    d_close = daily_ordered["close"].astype(float)
    d_prev_close = d_close.shift(1)
    tr_daily = pd.concat(
        [(d_high - d_low), (d_high - d_prev_close).abs(), (d_low - d_prev_close).abs()],
        axis=1,
    ).max(axis=1)
    atr14_raw = tr_daily.rolling(14, min_periods=5).mean().iloc[-1]
    atr14 = float(atr14_raw) if pd.notna(atr14_raw) and float(atr14_raw) > 0.0 else latest_close * 0.025
    atr_pct14 = round((atr14 / latest_close) * 100.0, 2) if latest_close > 0 else 2.5

    target_df = resample_ohlcv(daily_ordered, res_code)
    if len(target_df) < 10:
        return None

    date_strs = pd.to_datetime(target_df["date"]).dt.strftime("%Y-%m-%d")
    end_ts = pd.Timestamp(date_strs.iloc[-1])
    earliest_ts = pd.Timestamp(date_strs.iloc[0])
    start_ts = max(earliest_ts, end_ts - pd.DateOffset(days=int(spec["lookback_days"])))
    resolved_start = start_ts.strftime("%Y-%m-%d")
    resolved_end = end_ts.strftime("%Y-%m-%d")

    mask = (date_strs >= resolved_start) & (date_strs <= resolved_end)
    window_dates = date_strs.loc[mask].reset_index(drop=True)
    if len(window_dates) < 5:
        return None

    resolved_start = str(window_dates.iloc[0])
    resolved_end = str(window_dates.iloc[-1])
    oos_idx = max(0, int(len(window_dates) * 0.70))
    oos_start_date = (
        str(window_dates.iloc[oos_idx]) if len(window_dates) - oos_idx >= 5 else resolved_start
    )

    matching_indices = target_df.index[mask]
    first_idx = int(matching_indices[0])
    last_idx = int(matching_indices[-1])
    start_slice = max(0, first_idx - int(spec["warmup_bars"]))
    work_df = target_df.iloc[start_slice : last_idx + 1].reset_index(drop=True)
    work_dates = date_strs.iloc[start_slice : last_idx + 1].reset_index(drop=True)

    base_cfg = config or BacktestConfig()
    cfg = BacktestConfig(
        initial_capital=base_cfg.initial_capital,
        buy_fee_pct=base_cfg.buy_fee_pct,
        sell_fee_pct=base_cfg.sell_fee_pct,
        sell_tax_pct=base_cfg.sell_tax_pct,
        slippage_pct=base_cfg.slippage_pct,
        lot_size=base_cfg.lot_size,
        settlement_bars=base_cfg.settlement_bars,
        limit_threshold=base_cfg.limit_threshold,
        resolution=res_code,
    )
    engine = BacktestEngine(cfg)

    evaluated: list[tuple[dict[str, Any], dict[str, Any]]] = []
    for strat_key, params, label in spec["grid"]:
        strat = get_strategy(strat_key, params)
        res = engine.run(
            work_df,
            strat,
            start_date=resolved_start,
            end_date=resolved_end,
            lightweight=True,
            precomputed_dates=work_dates,
        )
        kpis = res.get("kpis")
        if not kpis:
            continue
        trades = res["trades"]
        trade_count = len(trades)
        closed_trades = [t for t in trades if t.get("status") == "Đã đóng"]
        win_count = sum(1 for t in closed_trades if float(t.get("pnl", 0.0)) > 0)
        loss_count = len(closed_trades) - win_count
        open_count = trade_count - len(closed_trades)
        in_position = bool(trades and str(trades[-1].get("status", "")).startswith("Đang mở"))

        row = {
            "strategy": strat_key,
            "strategyName": STRATEGY_LABELS.get(strat_key, strat.name),
            "params": params,
            "paramsLabel": label,
            "totalRet": round(float(kpis["totalRet"]), 2),
            "bhRet": round(float(kpis["bhRet"]), 2),
            "cagr": round(float(kpis["cagr"]), 2),
            "maxDd": round(float(kpis["maxDd"]), 2),
            "winRate": round(float(kpis["winRate"]), 1),
            "profitFactor": round(float(kpis["profitFactor"]), 2),
            "sharpe": round(float(kpis["sharpe"]), 2),
            "closedCount": int(kpis["closedCount"]),
            "tradeCount": trade_count,
            "winCount": win_count,
            "lossCount": loss_count,
            "openCount": open_count,
            "inPosition": in_position,
            "signal": res.get("nextSignal", "GIỮ"),
        }
        evaluated.append((row, res))

    if not evaluated:
        return None

    with_multi_trades = [pair for pair in evaluated if pair[0]["tradeCount"] >= 2]
    with_trades = with_multi_trades or [pair for pair in evaluated if pair[0]["tradeCount"] >= 1]
    pool = with_trades if with_trades else evaluated
    best_row, best_res = max(
        pool,
        key=lambda pair: (
            pair[0]["sharpe"] * 12.0
            + min(float(pair[0]["profitFactor"]), 4.0) * 8.0
            + float(pair[0]["totalRet"]) * 0.45
            - abs(float(pair[0]["maxDd"])) * 0.35,
            pair[0]["totalRet"],
        ),
    )

    best_trades = best_res.get("trades") or []
    win_pnls = [
        float(t.get("pnlPct", 0.0))
        for t in best_trades
        if t.get("status") == "Đã đóng" and float(t.get("pnlPct", 0.0)) > 0
    ]
    hold_days_list = [int(t.get("holdingDays", 0)) for t in best_trades if int(t.get("holdingDays", 0)) > 0]
    avg_holding_bars = round(sum(hold_days_list) / len(hold_days_list), 1) if hold_days_list else 0.0

    best_strat = get_strategy(best_row["strategy"], best_row["params"])
    oos_res = engine.run(
        work_df,
        best_strat,
        start_date=oos_start_date,
        end_date=resolved_end,
        lightweight=True,
        precomputed_dates=work_dates,
    )
    oos_ret = float(oos_res["kpis"]["totalRet"]) if oos_res.get("kpis") else 0.0

    expected_bars = max(10.0, float(spec["lookback_days"]) / (7.0 if res_code == "W" else 1.45))
    history_coverage = round(max(0.35, min(1.0, len(window_dates) / expected_bars)), 2)
    sec_info = get_symbol_sector_info(symbol)

    alpha = round(best_row["totalRet"] - best_row["bhRet"], 2)
    sig = best_row["signal"]
    in_pos = best_row["inPosition"]
    if sig == "MUA":
        buy_low = _round_hose_tick(latest_close * 0.99)
        buy_high = _round_hose_tick(latest_close * 1.02)
        buy_ref = _round_hose_tick(latest_close)
        buy_note = "Canh mua mở cửa / quanh tham chiếu (tránh đuổi quá +2%)"
    elif sig == "GIỮ" and in_pos:
        pullback = max(latest_close * 0.95, min(latest_close * 0.99, latest_close - 0.75 * atr14))
        buy_low = _round_hose_tick(pullback)
        buy_high = _round_hose_tick(latest_close * 1.005)
        buy_ref = _round_hose_tick((buy_low + buy_high) / 2.0)
        buy_note = "Canh mua nhịp rung lắc / điều chỉnh quanh hỗ trợ ngắn hạn"
    elif sig == "GIỮ":
        support = max(latest_close * 0.94, min(latest_close * 0.985, latest_close - 0.90 * atr14))
        buy_low = _round_hose_tick(support)
        buy_high = _round_hose_tick(latest_close)
        buy_ref = _round_hose_tick((buy_low + buy_high) / 2.0)
        buy_note = "Chờ tích lũy vùng hỗ trợ hoặc tín hiệu MUA mới"
    else:  # BÁN
        buy_low = _round_hose_tick(latest_close * 0.92)
        buy_high = _round_hose_tick(latest_close * 0.96)
        buy_ref = _round_hose_tick(latest_close * 0.94)
        buy_note = "Đang có tín hiệu BÁN — Chưa mua ngay, chờ điều chỉnh & tín hiệu mới"

    buy_low = min(buy_low, buy_high)
    buy_ref = min(max(buy_ref, buy_low), buy_high)
    stop_loss = _round_hose_tick(buy_ref * 0.93)

    # Target price, risk-reward & expected holding period calibrated by ATR14, winning trades & horizon
    horizon_caps = {
        "short": (6.0, 16.0, 2.5),
        "medium": (12.0, 28.0, 5.5),
        "long": (20.0, 45.0, 9.0),
        "5y": (30.0, 60.0, 13.0),
        "7y": (40.0, 75.0, 16.0),
        "10y": (50.0, 90.0, 20.0),
    }
    lo_u, hi_u, atr_mult = horizon_caps.get(h_key, (8.0, 20.0, 4.0))
    hist_win_avg = (sum(win_pnls) / len(win_pnls)) if win_pnls else (atr_pct14 * atr_mult)
    raw_upside = 0.55 * hist_win_avg + 0.45 * (atr_pct14 * atr_mult)
    upside_pct = max(lo_u, min(hi_u, raw_upside))
    target_price = _round_hose_tick(buy_ref * (1.0 + upside_pct / 100.0))
    if target_price <= buy_ref:
        target_price = _round_hose_tick(buy_ref * (1.0 + lo_u / 100.0))
    target_upside_pct = round(((target_price - buy_ref) / max(buy_ref, 1e-6)) * 100.0, 1)
    risk_reward = round((target_price - buy_ref) / max(buy_ref - stop_loss, 1.0), 2)

    if h_key == "short":
        bars_est = max(5, min(30, int(round(avg_holding_bars or 14))))
        expected_hold_text = f"~{bars_est} phiên (2–6 tuần)"
    elif h_key == "medium":
        bars_est = max(15, min(90, int(round(avg_holding_bars or 40))))
        expected_hold_text = f"~{bars_est} phiên (2–5 tháng)"
    elif h_key == "long":
        wks_est = max(8, min(52, int(round(avg_holding_bars or 20))))
        expected_hold_text = f"~{wks_est} tuần (6–15 tháng)"
    elif h_key == "5y":
        expected_hold_text = "1–2 năm (nắm giữ theo sóng lớn)"
    elif h_key == "7y":
        expected_hold_text = "2–3 năm (tích sản trung-dài hạn)"
    else:
        expected_hold_text = "3–5 năm (tích sản dài hạn)"

    return {
        "symbol": symbol.strip().upper(),
        "latestDate": latest_date,
        "latestClose": round(latest_close, 2),
        "dayChgPct": round(day_chg_pct, 2),
        "atrPct14": atr_pct14,
        "buyPriceLow": buy_low,
        "buyPriceHigh": buy_high,
        "buyPriceRef": buy_ref,
        "buyPriceNote": buy_note,
        "targetPrice": target_price,
        "targetUpsidePct": target_upside_pct,
        "riskReward": risk_reward,
        "expectedHoldText": expected_hold_text,
        "avgHoldingBars": avg_holding_bars,
        "stopLoss": stop_loss,
        "startDate": resolved_start,
        "endDate": resolved_end,
        "resolution": res_code,
        "historyCoverage": history_coverage,
        "sectorName": sec_info["sectorName"],
        "globalPeerLabel": sec_info["globalPeerLabel"],
        "bestStrategy": best_row["strategy"],
        "bestStrategyName": best_row["strategyName"],
        "params": best_row["params"],
        "paramsLabel": best_row["paramsLabel"],
        "totalRet": best_row["totalRet"],
        "bhRet": best_row["bhRet"],
        "alpha": alpha,
        "cagr": best_row["cagr"],
        "maxDd": best_row["maxDd"],
        "winRate": best_row["winRate"],
        "profitFactor": best_row["profitFactor"],
        "sharpe": best_row["sharpe"],
        "oosRetPct": round(oos_ret, 2),
        "tradeCount": best_row["tradeCount"],
        "closedCount": best_row["closedCount"],
        "winCount": best_row["winCount"],
        "lossCount": best_row["lossCount"],
        "openCount": best_row["openCount"],
        "inPosition": best_row["inPosition"],
        "signal": best_row["signal"],
    }


def _minmax_normalize(values: list[float]) -> list[float]:
    if not values:
        return []
    lo = min(values)
    hi = max(values)
    span = hi - lo
    if span <= 1e-9:
        return [0.5 for _ in values]
    return [(v - lo) / span for v in values]


def score_and_rank_candidates(
    candidates: list[dict[str, Any]],
    horizon: str,
    top_k: int = 5,
    config: Optional[BacktestConfig] = None,
    macro_snapshot: Optional[dict[str, Any]] = None,
) -> list[dict[str, Any]]:
    """Rank stocks by proven model validity (OOS/Alpha/Sharpe/PF), historical timing, and macro/market tailwinds."""
    if not candidates:
        return []

    oos_norm = _minmax_normalize([float(c["oosRetPct"]) for c in candidates])
    alpha_norm = _minmax_normalize([float(c["alpha"]) for c in candidates])
    sharpe_norm = _minmax_normalize([float(c["sharpe"]) for c in candidates])
    pf_norm = _minmax_normalize([min(float(c.get("profitFactor", 1.0)), 5.0) for c in candidates])
    dd_norm = _minmax_normalize([-abs(float(c["maxDd"])) for c in candidates])
    wr_norm = _minmax_normalize([float(c["winRate"]) for c in candidates])

    reg_obj = (macro_snapshot or {}).get("regime") or {}
    reg_code = reg_obj.get("code", "neutral")
    reg_label = reg_obj.get("label") or ("Tích cực" if reg_code == "bullish" else ("Thận trọng" if reg_code == "defensive" else "Trung lập"))
    reg_score_val = reg_obj.get("score")
    reg_tilt = 5.0 if reg_code == "bullish" else (-5.0 if reg_code == "defensive" else 0.0)

    scored: list[dict[str, Any]] = []
    for idx, item in enumerate(candidates):
        tc = int(item.get("tradeCount", 0))
        trade_conf = 1.0 if tc >= 3 else (0.90 if tc == 2 else (0.78 if tc == 1 else 0.40))
        cov = float(item.get("historyCoverage", 1.0))
        cov_mult = 0.75 + 0.25 * cov

        raw_model = 100.0 * (
            0.30 * oos_norm[idx]
            + 0.20 * alpha_norm[idx]
            + 0.18 * sharpe_norm[idx]
            + 0.14 * pf_norm[idx]
            + 0.10 * dd_norm[idx]
            + 0.08 * wr_norm[idx]
        )
        penalty = 0.0
        if float(item["oosRetPct"]) < 0.0:
            penalty += 6.0
        if float(item.get("profitFactor", 1.0)) < 1.0:
            penalty += 5.0
        proven_model_score = round(max(0.0, min(100.0, raw_model * trade_conf * cov_mult - penalty)), 1)

        macro_adj, macro_note, foreign_net_bn = compute_symbol_macro_adjustment(
            item["symbol"], macro_snapshot
        )
        macro_market_score = round(max(0.0, min(100.0, 52.0 + macro_adj * 5.0 + reg_tilt)), 1)

        sig = item["signal"]
        timing_score = 86.0 if sig == "MUA" else (68.0 if (sig == "GIỮ" and item["inPosition"]) else (52.0 if sig == "GIỮ" else 20.0))

        final_score = round(
            max(0.0, min(100.0, 0.55 * proven_model_score + 0.25 * macro_market_score + 0.20 * timing_score)),
            1,
        )

        alpha = float(item["alpha"])
        alpha_txt = (
            f"vượt Buy & Hold {alpha:+.1f}%"
            if alpha >= 0
            else f"({item['totalRet']:+.1f}% vs B&H {item['bhRet']:+.1f}%)"
        )
        sig_note = (
            "Tín hiệu MUA cho phiên tới."
            if sig == "MUA"
            else (
                "Đang giữ vị thế tăng trưởng."
                if (sig == "GIỮ" and item["inPosition"])
                else (
                    "Đang có tín hiệu BÁN cơ cấu."
                    if sig == "BÁN"
                    else "Chờ điểm kích hoạt MUA mới."
                )
            )
        )
        macro_suffix = f" | Vĩ mô/TT: {macro_note}" if macro_note else ""
        model_reason = (
            f"{item['bestStrategyName']} ({item['paramsLabel']}): "
            f"OOS 30% cuối {item['oosRetPct']:+.1f}%, Thắng {item['winRate']:.0f}%, Sharpe {item['sharpe']:.2f}, "
            f"PF {item['profitFactor']:.2f}, MaxDD {item['maxDd']:.1f}% ({alpha_txt}). {sig_note}"
        )
        nn_desc = (
            f"Khối ngoại mua ròng {foreign_net_bn:+.1f} tỷ"
            if foreign_net_bn >= 0.5
            else (
                f"Khối ngoại bán ròng {foreign_net_bn:+.1f} tỷ"
                if foreign_net_bn <= -0.5
                else "Khối ngoại giao dịch cân bằng"
            )
        )
        reg_sc_txt = f" ({float(reg_score_val):.0f}/100)" if isinstance(reg_score_val, (int, float)) else ""
        sector_lbl = item.get("sectorName") or "Cổ phiếu HOSE"
        macro_reason = (
            f"Ngành {sector_lbl}; vĩ mô VN {reg_label}{reg_sc_txt}; {nn_desc}."
            + (f" {macro_note}" if macro_note else "")
        ).strip()
        reason = (
            f"Kiểm chứng {item['bestStrategyName']} ({item['paramsLabel']}): "
            f"OOS 30% cuối {item['oosRetPct']:+.1f}%, Sharpe {item['sharpe']:.2f}, PF {item['profitFactor']:.2f}, "
            f"{alpha_txt}, MaxDD {item['maxDd']:.1f}%. {sig_note}{macro_suffix}"
        )
        scored.append(
            {
                **item,
                "score": final_score,
                "provenModelScore": proven_model_score,
                "macroMarketScore": macro_market_score,
                "foreignNetBn": foreign_net_bn,
                "macroAdj": macro_adj,
                "macroNote": macro_note,
                "modelReason": model_reason,
                "macroReason": macro_reason,
                "symbolNews": [],
                "reason": reason,
            }
        )

    scored.sort(
        key=lambda x: (x["score"], x["provenModelScore"], x["oosRetPct"], x["sharpe"]),
        reverse=True,
    )

    # Enrich top 10 finalists with live symbol news sentiment when live macro_snapshot is active
    if macro_snapshot:
        for cand in scored[:10]:
            try:
                s_news = fetch_symbol_live_news(cand["symbol"], limit=2, timeout=4)
            except Exception:
                s_news = []
            if s_news:
                cand["symbolNews"] = [
                    {"title": n["title"], "sentiment": n["sentiment"]} for n in s_news[:2]
                ]
                avg_s = sum(int(n.get("sentimentVal", 0)) for n in s_news) / len(s_news)
                if avg_s > 0.2:
                    cand["score"] = round(min(100.0, cand["score"] + 1.8), 1)
                    cand["macroMarketScore"] = round(min(100.0, cand["macroMarketScore"] + 4.0), 1)
                    cand["reason"] += f" | Tin mới: {s_news[0]['title'][:70]}"
                    cand["macroReason"] += f" Tin mới (+): {s_news[0]['title'][:75]}"
                elif avg_s < -0.2:
                    cand["score"] = round(max(0.0, cand["score"] - 1.8), 1)
                    cand["macroMarketScore"] = round(max(0.0, cand["macroMarketScore"] - 4.0), 1)
                    cand["macroReason"] += f" Lưu ý tin mới (-): {s_news[0]['title'][:75]}"

        scored.sort(
            key=lambda x: (x["score"], x["provenModelScore"], x["oosRetPct"], x["sharpe"]),
            reverse=True,
        )

    limited = scored[: max(1, int(top_k))]

    raw_weights: list[float] = []
    for item in limited:
        if item["signal"] == "BÁN":
            raw_weights.append(0.0)
        else:
            vol_clamped = max(1.2, min(6.0, float(item.get("atrPct14", 2.5))))
            sig_mult = 1.15 if item["signal"] == "MUA" else (1.0 if item["inPosition"] else 0.85)
            raw_weights.append((max(float(item["score"]), 20.0) / 100.0) * sig_mult / vol_clamped)

    regime_max_nav = 90.0
    if macro_snapshot and isinstance(macro_snapshot.get("regime"), dict):
        regime_max_nav = float(macro_snapshot["regime"].get("recommendedMaxNavPct", 90.0))

    active_indices = [i for i, w in enumerate(raw_weights) if w > 0.0]
    nav_pcts = [0] * len(limited)
    sum_w = sum(raw_weights)
    if sum_w > 0.0 and active_indices:
        target_total = min(regime_max_nav, 20.0 * len(active_indices))
        for i in active_indices:
            pct = round(target_total * (raw_weights[i] / sum_w))
            nav_pcts[i] = max(5, min(25, int(pct)))
        cap_int = int(round(max(25.0, min(95.0, regime_max_nav))))
        while sum(nav_pcts) > cap_int:
            largest_i = max(active_indices, key=lambda idx: nav_pcts[idx])
            if nav_pcts[largest_i] <= 5:
                break
            nav_pcts[largest_i] -= 1

    cfg = config or BacktestConfig()
    capital = float(cfg.initial_capital)
    buy_fee_rate = float(cfg.buy_fee_pct) / 100.0
    lot_size = int(cfg.lot_size)

    ranked: list[dict[str, Any]] = []
    for rank_idx, row in enumerate(limited, start=1):
        nav_pct = int(nav_pcts[rank_idx - 1])
        alloc_vnd = int(round(capital * (nav_pct / 100.0)))
        buy_ref = float(row.get("buyPriceRef") or row["latestClose"])
        unit_cost = buy_ref * (1.0 + buy_fee_rate)
        shares = (
            int((alloc_vnd + 1e-9) // (unit_cost * lot_size)) * lot_size
            if (nav_pct > 0 and unit_cost > 0)
            else 0
        )
        ranked.append(
            {
                **row,
                "rank": rank_idx,
                "navPct": nav_pct,
                "suggestedAllocVnd": alloc_vnd,
                "suggestedShares": shares,
            }
        )
    return ranked


def recommend_top_stocks(
    horizon: str = "short",
    top_k: int = 5,
    config: Optional[BacktestConfig] = None,
    watchlist_path: Union[str, Path] = "watchlist.txt",
    cache_dir: Union[str, Path] = "data_cache",
    force_refresh: bool = False,
    preloaded_dfs: Optional[dict[str, pd.DataFrame]] = None,
    progress_cb: Optional[Callable[[dict[str, Any]], None]] = None,
    macro_snapshot: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    """Scan VN100 HOSE stocks, optimize strategy per stock for the horizon, and return Top K."""
    t0 = time.perf_counter()
    h_key = (horizon or "short").strip().lower()
    if h_key not in HORIZON_SPECS:
        raise ValueError(f"Khung thời gian không hợp lệ: {horizon!r}. Hỗ trợ: short, medium, long.")

    spec = HORIZON_SPECS[h_key]
    loaded_data: dict[str, pd.DataFrame] = {}

    if preloaded_dfs is not None:
        for sym, df in preloaded_dfs.items():
            clean = sym.strip().upper()
            if clean and not is_index_symbol(clean) and df is not None and not df.empty:
                loaded_data[clean] = df
    else:
        universe = build_stock_universe(
            watchlist_path=watchlist_path, cache_dir=cache_dir, force_refresh=force_refresh
        )
        total_uni = len(universe)
        if progress_cb:
            progress_cb(
                {
                    "phase": "fetching",
                    "done": 0,
                    "total": total_uni,
                    "pct": 5,
                    "message": f"Đang tải dữ liệu {total_uni} mã VN100 từ VNDirect/Cache...",
                }
            )

        def _fetch_one(sym: str) -> tuple[str, Optional[pd.DataFrame]]:
            try:
                return sym, load_data(
                    sym,
                    resolution="D",
                    force_refresh=force_refresh,
                    cache_dir=cache_dir,
                )
            except Exception:
                return sym, None

        fetched_count = 0
        with ThreadPoolExecutor(max_workers=10) as pool:
            futures = [pool.submit(_fetch_one, s) for s in universe]
            for fut in as_completed(futures):
                sym, df = fut.result()
                fetched_count += 1
                if df is not None and not df.empty:
                    loaded_data[sym] = df
                if progress_cb and (fetched_count % 5 == 0 or fetched_count == total_uni):
                    pct = 5 + int(round((fetched_count / max(1, total_uni)) * 40))
                    progress_cb(
                        {
                            "phase": "fetching",
                            "done": fetched_count,
                            "total": total_uni,
                            "pct": pct,
                            "message": f"Đang tải dữ liệu VN100 ({fetched_count}/{total_uni} mã)...",
                        }
                    )

    ordered_syms = sorted(loaded_data.keys())
    total_loaded = len(ordered_syms)
    candidates: list[dict[str, Any]] = []
    for idx, sym in enumerate(ordered_syms, start=1):
        daily_df = loaded_data[sym]
        res = evaluate_stock_for_horizon(sym, daily_df, h_key, config=config)
        if res is not None:
            candidates.append(res)
        if progress_cb and (idx % 5 == 0 or idx == total_loaded):
            pct = 45 + int(round((idx / max(1, total_loaded)) * 52))
            progress_cb(
                {
                    "phase": "evaluating",
                    "done": idx,
                    "total": total_loaded,
                    "pct": pct,
                    "message": f"Đang tối ưu hóa chiến lược ({idx}/{total_loaded} mã VN100)...",
                }
            )

    if not candidates:
        raise ValueError("Không đủ dữ liệu cổ phiếu hợp lệ để phân tích đề xuất.")

    ranked = score_and_rank_candidates(
        candidates, h_key, top_k=top_k, config=config, macro_snapshot=macro_snapshot
    )
    elapsed_ms = int(round((time.perf_counter() - t0) * 1000))

    macro_regime: Optional[dict[str, Any]] = None
    if macro_snapshot and isinstance(macro_snapshot.get("regime"), dict):
        reg = macro_snapshot["regime"]
        mkt = macro_snapshot.get("market") or {}
        vcb = macro_snapshot.get("vcbFx") or {}
        macro_regime = {
            "score": reg.get("score"),
            "code": reg.get("code"),
            "label": reg.get("label"),
            "recommendedMaxNavPct": reg.get("recommendedMaxNavPct"),
            "summaryText": reg.get("summaryText"),
            "foreignNetBn": mkt.get("foreignNetBn"),
            "breadthPct": mkt.get("breadthPct"),
            "usdVndSell": vcb.get("sell"),
        }

    if progress_cb:
        progress_cb(
            {
                "phase": "done",
                "done": total_loaded,
                "total": total_loaded,
                "pct": 100,
                "message": f"Hoàn tất phân tích {len(candidates)} mã VN100!",
            }
        )

    return {
        "horizon": h_key,
        "horizonLabel": spec["label"],
        "resolution": spec["resolution"],
        "description": spec["description"],
        "universeSource": "Rổ VN100 chính thức (HOSE)",
        "universeSymbols": ordered_syms,
        "universeCount": len(candidates),
        "strategiesPerStock": len(spec["grid"]),
        "totalEvaluations": len(candidates) * len(spec["grid"]),
        "totalAllocatedNavPct": sum(int(r["navPct"]) for r in ranked),
        "macroRegime": macro_regime,
        "elapsedMs": elapsed_ms,
        "recommendations": ranked,
    }
