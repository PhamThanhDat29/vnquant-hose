from __future__ import annotations

import html
import re
import unicodedata
from pathlib import Path
from typing import Any, Callable, Optional, Union

import pandas as pd

from src.data_loader import INDEX_SYMBOLS, is_index_symbol, load_data, read_watchlist
from src.engine import BacktestConfig
from src.macro_market import get_macro_market_snapshot
from src.optimizer import run_strategy_analysis
from src.pattern_analog import find_pattern_analogs
from src.recommender import (
    DEFAULT_VN100_UNIVERSE,
    evaluate_stock_for_horizon,
    recommend_top_stocks,
)
from src.scanner import scan_watchlist
from src.strategies import RSIMeanReversionStrategy, get_strategy
from src.telegram_notifier import (
    format_macro_market_message,
    format_recommendations_message,
    format_scanner_message,
    get_telegram_credentials,
    send_telegram_chat_action,
    send_telegram_message,
)

NON_TICKER_WORDS = {
    "MUA", "BAN", "GIA", "NAO", "HOM", "NAY", "TOP", "NAV", "RSI", "SMA", "EMA",
    "MACD", "ATR", "ADX", "CCI", "MFI", "OBV", "OOS", "CAGR", "HOSE", "HNX",
    "UPCOM", "ALL", "USD", "CHO", "XEM", "HOI", "LAM", "TOT", "HON", "HAY",
    "THE", "SAO", "NHU", "KHI", "VOI", "CUA", "TRONG", "NGAN", "TRUNG", "DAI",
    "HAN", "BOT", "APP", "WEB", "WIN", "MAX", "MIN", "PCT", "LOI", "NHUAN",
}


def _strip_accents(text: str) -> str:
    nfd = unicodedata.normalize("NFD", text or "")
    return "".join(ch for ch in nfd if unicodedata.category(ch) != "Mn").replace("đ", "d").replace("Đ", "D")


def _known_symbol_set(
    watchlist_path: Union[str, Path] = "watchlist.txt",
    extra_symbols: Optional[list[str]] = None,
) -> set[str]:
    known = set(DEFAULT_VN100_UNIVERSE) | set(INDEX_SYMBOLS)
    if Path(watchlist_path).exists():
        known.update(read_watchlist(watchlist_path))
    if extra_symbols:
        known.update(s.strip().upper() for s in extra_symbols if s.strip())
    return known


def extract_symbols_from_text(
    text: str,
    watchlist_path: Union[str, Path] = "watchlist.txt",
    extra_symbols: Optional[list[str]] = None,
) -> list[str]:
    """Extract valid HOSE/VN100/index ticker symbols mentioned in a user message."""
    if not text:
        return []
    known = _known_symbol_set(watchlist_path=watchlist_path, extra_symbols=extra_symbols)
    found: list[str] = []
    seen: set[str] = set()

    def _add(sym: str) -> None:
        up = sym.strip().upper()
        if up and up not in seen:
            seen.add(up)
            found.append(up)

    # 1. Explicit ticker cues work even for symbols outside VN100
    explicit_pat = re.compile(
        r"(?:/gia|/toiuu|/mua|/dudoan|/mauhinh|/ma|\bmã|\bcp|\bcổ\s+phiếu)\s+([A-Za-z0-9]{3,10})\b",
        re.IGNORECASE,
    )
    for m in explicit_pat.finditer(text):
        cand = m.group(1).upper()
        if cand not in NON_TICKER_WORDS:
            _add(cand)

    # 2. Match known VN100 / watchlist / index tickers across tokens
    for m in re.finditer(r"\b([A-Za-z0-9]{3,10})\b", text):
        tok = m.group(1)
        up = tok.upper()
        if up not in known:
            continue
        # Guard against "100 triệu VND" currency false positive
        if up == "VND":
            prefix = text[max(0, m.start() - 18) : m.start()].lower()
            has_money_ctx = bool(re.search(r"(\d|triệu|trieu|nghìn|nghin|tỷ|ty|vốn|von|tiền|tien)\s*$", prefix))
            has_stock_cue = bool(re.search(r"(mã|ma|cp|cổ\s*phiếu|co\s*phieu|/gia|/toiuu|/dudoan)\s*$", prefix))
            if has_money_ctx and not has_stock_cue:
                continue
        _add(up)

    return found


def _fmt_price(val: float, is_idx: bool = False) -> str:
    return f"{float(val):,.2f}" if is_idx else f"{int(round(float(val))):,}"


def _compute_stock_snapshot(sym: str, df: pd.DataFrame) -> dict[str, Any]:
    ordered = df.sort_values("date").reset_index(drop=True)
    closes = ordered["close"].astype(float)
    highs = ordered["high"].astype(float)
    lows = ordered["low"].astype(float)
    vols = ordered["volume"].astype(float)

    n = len(ordered)
    latest_close = float(closes.iloc[-1])
    prev_close = float(closes.iloc[-2]) if n >= 2 else latest_close
    day_chg = ((latest_close - prev_close) / prev_close) * 100.0 if prev_close > 0 else 0.0
    latest_date = pd.Timestamp(ordered["date"].iloc[-1]).strftime("%Y-%m-%d")

    def _ret_bars(k: int) -> Optional[float]:
        if n <= k:
            return None
        base = float(closes.iloc[-1 - k])
        return round(((latest_close - base) / base) * 100.0, 2) if base > 0 else None

    sma20 = float(closes.rolling(20, min_periods=20).mean().iloc[-1]) if n >= 20 else None
    sma50 = float(closes.rolling(50, min_periods=50).mean().iloc[-1]) if n >= 50 else None
    sma200 = float(closes.rolling(200, min_periods=200).mean().iloc[-1]) if n >= 200 else None
    rsi_series = RSIMeanReversionStrategy._wilder_rsi(closes, 14)
    rsi14 = float(rsi_series.iloc[-1]) if pd.notna(rsi_series.iloc[-1]) else 50.0

    latest_vol = float(vols.iloc[-1])
    vol_ma20 = float(vols.rolling(20, min_periods=5).mean().iloc[-1])
    vol_ratio = (latest_vol / vol_ma20) if vol_ma20 > 0 else 1.0

    prev_c = closes.shift(1)
    tr = pd.concat([(highs - lows), (highs - prev_c).abs(), (lows - prev_c).abs()], axis=1).max(axis=1)
    atr14 = float(tr.rolling(14, min_periods=5).mean().iloc[-1])
    atr_pct = (atr14 / latest_close) * 100.0 if latest_close > 0 else 2.5

    return {
        "symbol": sym.upper(),
        "isIndex": is_index_symbol(sym),
        "latestDate": latest_date,
        "close": latest_close,
        "dayChgPct": round(day_chg, 2),
        "volume": int(round(latest_vol)),
        "volRatio": round(vol_ratio, 2),
        "ret5": _ret_bars(5),
        "ret20": _ret_bars(20),
        "ret60": _ret_bars(60),
        "ret250": _ret_bars(250),
        "sma20": round(sma20, 2) if sma20 is not None else None,
        "sma50": round(sma50, 2) if sma50 is not None else None,
        "sma200": round(sma200, 2) if sma200 is not None else None,
        "rsi14": round(rsi14, 1),
        "atrPct": round(atr_pct, 2),
    }


def _answer_help_message(app_url: str) -> str:
    return (
        "<b>🤖 VNQuant Bot — Trợ lý Định lượng Chứng khoán HOSE</b>\n\n"
        "Tôi kết nối trực tiếp với dữ liệu &amp; bộ máy phân tích của ứng dụng VNQuant "
        "(giá VNDirect real-time, 14 chiến lược PTKT, tối ưu hóa rổ <b>100 mã VN100</b>, "
        "và mô hình Mẫu hình Quá khứ).\n\n"
        "<b>Các lệnh &amp; câu hỏi bạn có thể nhắn ngay:</b>\n"
        "• <code>/top5</code> hoặc <i>\"ngắn hạn nên mua mã nào?\"</i> → Top 5 VN100 tối ưu (% NAV &amp; vùng mua)\n"
        "• <code>/trunghan</code> / <code>/daihan</code> → Top 5 VN100 Trung hạn (1N) / Dài hạn (3N)\n"
        "• <code>/gia FPT</code> hoặc <i>\"giá HPG hôm nay thế nào?\"</i> → Giá, thanh khoản, RSI, xu hướng MA\n"
        "• <code>/toiuu HPG</code> hoặc <i>\"HPG có nên mua không, khi nào bán?\"</i> → Chiến lược tối ưu #1 &amp; điểm Mua/Bán\n"
        "• <code>/dudoan VCB</code> hoặc <i>\"mẫu hình quá khứ VCB sắp tới sao?\"</i> → Dự phóng 5–20 phiên\n"
        "• <i>\"So sánh FPT và MWG\"</i> → Đối chiếu trực tiếp 2 cổ phiếu\n"
        "• <code>/vimo</code> hoặc <i>\"Vĩ mô, khối ngoại, tỷ giá hôm nay thế nào?\"</i> → Tác động vĩ mô &amp; dòng tiền\n"
        "• <code>/quet</code> → Quét tín hiệu MUA/BÁN toàn bộ Watchlist\n"
        f"\n🌐 Web App: {html.escape(app_url)}"
    )


def _answer_knowledge_question(ascii_low: str, app_url: str) -> Optional[str]:
    if "cagr" in ascii_low:
        return (
            "<b>📘 CAGR là gì trong VNQuant?</b>\n"
            "• <b>CAGR</b> (<i>Compound Annual Growth Rate</i>) là <b>tốc độ tăng trưởng kép hàng năm (%)</b>.\n"
            "• Chỉ số này quy đổi tổng lãi/lỗ của chiến lược trong bất kỳ khoảng ngày nào về mức sinh lời trung bình mỗi năm, "
            "giúp bạn so sánh công bằng giữa backtest 3 tháng, 1 năm và 3 năm hoặc so với gửi tiết kiệm.\n"
            f"🌐 {html.escape(app_url)}"
        )
    if "drawdown" in ascii_low or "sut giam" in ascii_low or "markdown" in ascii_low:
        return (
            "<b>📘 Max Drawdown là gì?</b>\n"
            "• <b>Max Drawdown (%)</b> đo mức <b>sụt giảm tài sản lớn nhất tính từ đỉnh xuống đáy</b> trong quá khứ.\n"
            "• Ví dụ Max Drawdown <code>-15%</code> nghĩa là ở giai đoạn xấu nhất, tài khoản từng tụt tối đa 15% từ đỉnh trước đó.\n"
            "• Chỉ số này càng sát <code>0%</code> thì chiến lược giữ tiền càng tốt.\n"
            f"🌐 {html.escape(app_url)}"
        )
    if "sharpe" in ascii_low or "profit factor" in ascii_low:
        return (
            "<b>📘 Sharpe Ratio &amp; Profit Factor trong VNQuant:</b>\n"
            "• <b>Sharpe Ratio:</b> Tỷ lệ lợi nhuận vượt trội trên mỗi đơn vị biến động rủi ro (trên <code>1.0</code> là khá tốt, trên <code>2.0</code> rất xuất sắc).\n"
            "• <b>Profit Factor:</b> Tổng tiền lãi của các lệnh thắng chia cho tổng tiền lỗ của các lệnh thua (trên <code>1.5</code> cho thấy lợi thế thống kê rõ rệt).\n"
            f"🌐 {html.escape(app_url)}"
        )
    if "t+2" in ascii_low or "quy tac" in ascii_low or "tran" in ascii_low or "lo 100" in ascii_low:
        return (
            "<b>⚖️ 6 Quy tắc Thị trường Việt Nam (HOSE) trong VNQuant:</b>\n"
            "1. <b>Long-only:</b> Chỉ mua cơ sở, không bán khống.\n"
            "2. <b>Lô chẵn 100:</b> Khối lượng mua luôn làm tròn xuống bội số 100 cổ phiếu.\n"
            "3. <b>Thanh toán T+2.5 (khung Ngày):</b> Mua tại phiên <code>i</code> chỉ được bán từ phiên <code>i + 3</code> trở đi.\n"
            "4. <b>Zero Look-ahead Bias:</b> Tín hiệu tính lúc Đóng cửa <code>t</code> chỉ khớp ở Mở cửa <code>t + 1</code>.\n"
            "5. <b>Phí &amp; Thuế mặc định:</b> Phí mua <code>0.15%</code>, phí bán <code>0.15%</code>, thuế TNCN bán <code>0.10%</code>.\n"
            "6. <b>Biên độ trần/sàn HOSE ±7%:</b> Từ chối Mua nếu mở cửa khóa trần (<code>+6.8%</code>) và đẩy lệnh Bán sang phiên sau nếu khóa sàn (<code>-6.8%</code>).\n"
            f"🌐 {html.escape(app_url)}"
        )
    if "14 chien luoc" in ascii_low or "chi bao" in ascii_low:
        return (
            "<b>🧠 14 Chiến lược Phân tích Kỹ thuật trong VNQuant:</b>\n"
            "• <b>Xu hướng:</b> SMA Crossover, EMA Crossover, SuperTrend (ATR), Ichimoku Cloud, ADX + DMI, Donchian Breakout.\n"
            "• <b>Động lượng &amp; Đảo chiều:</b> RSI Mean Reversion, Stochastic (%K/%D), CCI.\n"
            "• <b>Dòng tiền &amp; Khối lượng:</b> MFI (Money Flow Index), OBV + EMA.\n"
            "• <b>Kết hợp đa chỉ báo:</b> Trend Pullback (SMA + RSI), Bollinger Bands + RSI, MACD + Trend EMA.\n"
            f"🌐 {html.escape(app_url)}"
        )
    if "vn100" in ascii_low or "danh sach" in ascii_low or "bao nhieu ma" in ascii_low or "toan bo" in ascii_low:
        return (
            "<b>📋 Phạm vi cổ phiếu phân tích của VNQuant:</b>\n"
            "• Bộ đề xuất Top 5 quét tự động toàn bộ <b>100 cổ phiếu trong rổ VN100 chính thức</b> trên sàn HOSE "
            "(cộng thêm các mã bạn thêm vào <code>watchlist.txt</code>), loại bỏ chỉ số như <code>VNINDEX</code>.\n"
            "• Nhắn <code>/top5</code> để xem kết quả mới nhất!\n"
            f"🌐 {html.escape(app_url)}"
        )
    return None


def _answer_price_snapshot(sym: str, df: pd.DataFrame, app_url: str) -> str:
    snap = _compute_stock_snapshot(sym, df)
    is_idx = snap["isIndex"]
    px = _fmt_price(snap["close"], is_idx)
    unit = "điểm" if is_idx else "đ"
    sl_txt = "" if is_idx else f" • SL -7%: <code>{_fmt_price(snap['close'] * 0.93)}đ</code>"

    trend_parts: list[str] = []
    if snap["sma20"] is not None:
        rel20 = "trên" if snap["close"] >= snap["sma20"] else "dưới"
        trend_parts.append(f"{rel20} SMA20 (<code>{_fmt_price(snap['sma20'], is_idx)}</code>)")
    if snap["sma50"] is not None:
        rel50 = "trên" if snap["close"] >= snap["sma50"] else "dưới"
        trend_parts.append(f"{rel50} SMA50 (<code>{_fmt_price(snap['sma50'], is_idx)}</code>)")
    if snap["sma200"] is not None:
        rel200 = "trên" if snap["close"] >= snap["sma200"] else "dưới"
        trend_parts.append(f"{rel200} SMA200 (<code>{_fmt_price(snap['sma200'], is_idx)}</code>)")

    rsi = snap["rsi14"]
    rsi_state = "Quá mua" if rsi >= 70 else ("Quá bán" if rsi <= 30 else "Trung tính")
    r5 = f"{snap['ret5']:+.1f}%" if snap["ret5"] is not None else "N/A"
    r20 = f"{snap['ret20']:+.1f}%" if snap["ret20"] is not None else "N/A"
    r60 = f"{snap['ret60']:+.1f}%" if snap["ret60"] is not None else "N/A"
    r250 = f"{snap['ret250']:+.1f}%" if snap["ret250"] is not None else "N/A"

    return (
        f"<b>📈 Dữ liệu VNDirect — {html.escape(snap['symbol'])} ({snap['latestDate']})</b>\n"
        f"• Giá đóng cửa: <code>{px}{unit}</code> (<b>{snap['dayChgPct']:+.2f}%</b>){sl_txt}\n"
        f"• Khối lượng: <code>{snap['volume']:,}</code> (gấp <b>{snap['volRatio']:.2f}×</b> TB 20 phiên) • Biến động ATR14: <code>{snap['atrPct']:.2f}%</code>\n"
        f"• Biến động giá: 5p <b>{r5}</b> | 1T <b>{r20}</b> | 3T <b>{r60}</b> | 1N <b>{r250}</b>\n"
        f"• RSI(14): <code>{rsi:.1f}</code> (<i>{rsi_state}</i>)\n"
        f"• Vị thế MA: {', '.join(trend_parts) if trend_parts else 'Chưa đủ dữ liệu MA'}\n\n"
        f"💡 Nhắn <code>/toiuu {html.escape(snap['symbol'])}</code> để tìm chỉ báo sinh lời cao nhất hoặc "
        f"<code>/dudoan {html.escape(snap['symbol'])}</code> để xem mẫu hình quá khứ.\n"
        f"🌐 {html.escape(app_url)}"
    )


def _answer_optimize_stock(sym: str, df: pd.DataFrame, app_url: str) -> str:
    ordered = df.sort_values("date").reset_index(drop=True)
    end_d = pd.Timestamp(ordered["date"].iloc[-1]).strftime("%Y-%m-%d")
    earliest_d = pd.Timestamp(ordered["date"].iloc[0]).strftime("%Y-%m-%d")
    start_d = max(earliest_d, (pd.Timestamp(end_d) - pd.DateOffset(years=1)).strftime("%Y-%m-%d"))

    ana = run_strategy_analysis(
        df=ordered,
        symbol=sym,
        resolution="D",
        start_date=start_d,
        end_date=end_d,
        metric="totalRet",
        strategy_filter="all",
        min_trades=1,
        top_n=3,
        config=BacktestConfig(initial_capital=100_000_000.0, resolution="D"),
    )
    best = ana.get("best") or {}
    bm = ana.get("benchmark") or {}
    summary = best.get("summary") or {}

    rec = None if is_index_symbol(sym) else evaluate_stock_for_horizon(sym, ordered, "medium")
    sig = best.get("nextSignal", "GIỮ")
    sig_emoji = "🟢 MUA" if sig == "MUA" else ("🔴 BÁN" if sig == "BÁN" else "⚪ GIỮ")

    snap = _compute_stock_snapshot(sym, ordered)
    is_idx = snap["isIndex"]
    px = _fmt_price(snap["close"], is_idx)

    zone_line = ""
    if rec:
        zone_line = (
            f"• Vùng giá mua gợi ý: <code>{_fmt_price(rec['buyPriceLow'])} – {_fmt_price(rec['buyPriceHigh'])}đ</code> "
            f"| SL -7%: <code>{_fmt_price(rec['stopLoss'])}đ</code>\n"
            f"• Ghi chú vào lệnh: <i>{html.escape(str(rec['buyPriceNote']))}</i>\n"
        )

    return (
        f"<b>⚡ TỐI ƯU HÓA CHIẾN LƯỢC — {html.escape(sym.upper())} (1 năm, khung Ngày)</b>\n"
        f"• Giá hiện tại ({snap['latestDate']}): <code>{px}</code> ({snap['dayChgPct']:+.2f}%)\n"
        f"• Tín hiệu phiên tới: <b>{sig_emoji}</b>\n"
        f"{zone_line}"
        f"• Chiến lược #1 (quét {ana.get('evaluatedCount', 0)} cấu hình): <b>{html.escape(str(best.get('strategyName', '')))}</b> "
        f"(<code>{html.escape(str(best.get('paramsLabel', '')))}</code>)\n"
        f"• Hiệu suất: <b>{float(best.get('totalRet', 0)):+.2f}%</b> (Buy &amp; Hold: {float(bm.get('bhRet', 0)):+.2f}%) | "
        f"Win: <b>{float(best.get('winRate', 0)):.1f}%</b> | MaxDD: <code>{float(best.get('maxDd', 0)):.2f}%</code> | "
        f"OOS 30%: <b>{float(best.get('oosRetPct', 0)):+.2f}%</b>\n\n"
        f"<b>📖 Tóm tắt dễ hiểu:</b>\n"
        f"• {html.escape(str(summary.get('tradeSummary', '')))}\n"
        f"• <b>Khi nào MUA:</b> {html.escape(str(summary.get('buyRule', '')))}\n"
        f"• <b>Khi nào BÁN:</b> {html.escape(str(summary.get('sellRule', '')))}\n"
        f"\n🌐 {html.escape(app_url)}"
    )


def _answer_pattern_analog(sym: str, df: pd.DataFrame, app_url: str) -> str:
    res = find_pattern_analogs(
        df=df,
        window=20,
        horizon=20,
        top_k=8,
        mode="seasonal",
        seasonal_days=45,
        symbol=sym,
    )
    stats = res.get("summary") or {}
    is_idx = is_index_symbol(sym)
    cur_px = _fmt_price(res.get("latestClose", 0), is_idx)
    p25_px = _fmt_price(stats.get("projectedP25", 0), is_idx)
    med_px = _fmt_price(stats.get("projectedMedian", 0), is_idx)
    p75_px = _fmt_price(stats.get("projectedP75", 0), is_idx)

    top_matches = (res.get("matches") or [])[:3]
    match_lines = [
        f"  {m['rank']}. <code>{m['startDate']} → {m['endDate']}</code> (giống <b>{m['similarityPct']:.0f}%</b>) → Sau 20p: <b>{m['retHorizonPct']:+.1f}%</b>"
        for m in top_matches
    ]

    return (
        f"<b>🔮 MẪU HÌNH QUÁ KHỨ — {html.escape(sym.upper())} ({res.get('latestDate', '')})</b>\n"
        f"<i>So khớp 20 phiên gần nhất cùng thời điểm trong năm (±45 ngày), dự phóng 20 phiên tới:</i>\n"
        f"• Giá hiện tại: <code>{cur_px}</code>\n"
        f"• Xác suất tăng sau 20 phiên: <b>{float(stats.get('winRateHorizon', 0)):.1f}%</b> ({stats.get('matchCount', 0)} mẫu tương đồng)\n"
        f"• Lợi nhuận trung vị: 5p <b>{float(stats.get('medianRet5', 0)):+.2f}%</b> | "
        f"10p <b>{float(stats.get('medianRet10', 0)):+.2f}%</b> | "
        f"20p <b>{float(stats.get('medianRetHorizon', 0)):+.2f}%</b>\n"
        f"• Biên độ giá quy đổi 20p (P25 / Trung vị / P75): <code>{p25_px}</code> / <b><code>{med_px}</code></b> / <code>{p75_px}</code>\n"
        f"• <b>Top 3 giai đoạn giống nhất:</b>\n" + "\n".join(match_lines) + "\n\n"
        "<i>Lưu ý: Xác suất thống kê lịch sử chỉ mang tính tham khảo.</i>\n"
        f"🌐 {html.escape(app_url)}"
    )


def _answer_compare_stocks(
    sym1: str, df1: pd.DataFrame, sym2: str, df2: pd.DataFrame, app_url: str
) -> str:
    s1 = _compute_stock_snapshot(sym1, df1)
    s2 = _compute_stock_snapshot(sym2, df2)
    e1 = None if s1["isIndex"] else evaluate_stock_for_horizon(sym1, df1, "medium")
    e2 = None if s2["isIndex"] else evaluate_stock_for_horizon(sym2, df2, "medium")

    def _fmt_block(s: dict[str, Any], e: Optional[dict[str, Any]]) -> str:
        px = _fmt_price(s["close"], s["isIndex"])
        r20 = f"{s['ret20']:+.1f}%" if s["ret20"] is not None else "N/A"
        r250 = f"{s['ret250']:+.1f}%" if s["ret250"] is not None else "N/A"
        base = (
            f"<b>📌 {html.escape(s['symbol'])}</b> — <code>{px}</code> ({s['dayChgPct']:+.2f}%)\n"
            f"• 1T: <b>{r20}</b> | 1N: <b>{r250}</b> | RSI(14): <code>{s['rsi14']:.1f}</code> | ATR: <code>{s['atrPct']:.2f}%</code>"
        )
        if e:
            base += (
                f"\n• Tối ưu 1N: <b>{html.escape(e['bestStrategyName'])}</b> (<i>{html.escape(e['paramsLabel'])}</i>) "
                f"→ <b>{e['totalRet']:+.1f}%</b> | MaxDD <code>{e['maxDd']:.1f}%</code> | Win {e['winRate']:.0f}% | "
                f"Tín hiệu: <b>{e['signal']}</b> | Vùng mua <code>{_fmt_price(e['buyPriceLow'])}–{_fmt_price(e['buyPriceHigh'])}</code>"
            )
        return base

    return (
        f"<b>⚖️ SO SÁNH {html.escape(sym1)} vs {html.escape(sym2)}</b>\n\n"
        f"{_fmt_block(s1, e1)}\n\n"
        f"{_fmt_block(s2, e2)}\n\n"
        f"🌐 {html.escape(app_url)}"
    )


def generate_bot_reply(
    text: str,
    *,
    get_recommendations_fn: Optional[Callable[[str], dict[str, Any]]] = None,
    get_macro_fn: Optional[Callable[[], dict[str, Any]]] = None,
    load_data_fn: Callable[..., pd.DataFrame] = load_data,
    scan_watchlist_fn: Callable[..., list[dict[str, Any]]] = scan_watchlist,
    cache_dir: Union[str, Path] = "data_cache",
    watchlist_path: Union[str, Path] = "watchlist.txt",
    app_url: str = "https://vnquant-hose.onrender.com",
    send_progress_fn: Optional[Callable[[str], None]] = None,
) -> str:
    """Route an incoming Vietnamese question or slash command to live VNQuant database & analytics."""
    raw = (text or "").strip()
    if not raw:
        return _answer_help_message(app_url)

    low = raw.lower()
    ascii_low = _strip_accents(low)
    cmd = low.split()[0].split("@")[0] if low.startswith("/") else ""

    if cmd in {"/start", "/help"}:
        return _answer_help_message(app_url)

    symbols = extract_symbols_from_text(raw, watchlist_path=watchlist_path)

    # Pure greeting when no ticker and no action cue
    greeting_cues = ("xin chao", "chao bot", "hello", "ban la ai", "ban lam duoc gi", "huong dan")
    if not symbols and any(g in ascii_low for g in greeting_cues) and len(ascii_low) <= 60:
        return _answer_help_message(app_url)

    # Knowledge / App Rules Q&A (when no specific ticker is requested)
    if not symbols:
        knowledge_ans = _answer_knowledge_question(ascii_low, app_url)
        if knowledge_ans:
            return knowledge_ans

    # Real-Time Macro, Foreign Flow, FX & Market News
    macro_cues = (
        "vi mo", "vimo", "thi truong hom nay", "khoi ngoai", "nuoc ngoai",
        "ty gia", "usd", "gia vang", "gia dau", "brent", "dxy", "tin tuc", "tin nong",
    )
    if cmd in {"/vimo", "/macro", "/tintuc"} or (not symbols and any(k in ascii_low for k in macro_cues)):
        if send_progress_fn:
            send_progress_fn("⏳ Đang tổng hợp dữ liệu Vĩ mô, Tỷ giá, Khối ngoại & Tin tức mới nhất...")
        macro_snap = (
            get_macro_fn()
            if get_macro_fn is not None
            else get_macro_market_snapshot(cache_dir=cache_dir)
        )
        return format_macro_market_message(macro_snap, app_url=app_url)

    # Watchlist Scanner
    if cmd in {"/quet", "/watchlist"} or (
        not symbols
        and any(k in ascii_low for k in ("quet tin hieu", "watchlist", "danh sach theo doi", "ma nao dang mua"))
    ):
        if send_progress_fn:
            send_progress_fn("⏳ Đang quét tín hiệu Watchlist trên dữ liệu VNDirect mới nhất...")
        strat = get_strategy("macd_trend")
        rows = scan_watchlist_fn(
            strategy_key="macd_trend",
            alloc_capital=50_000_000.0,
            capital=100_000_000.0,
            watchlist_path=watchlist_path,
            cache_dir=cache_dir,
            force_refresh=False,
            resolution="D",
        )
        return format_scanner_message(rows=rows, strategy_name=strat.name, resolution="D", app_url=app_url)

    # Top 5 VN100 Recommendations
    is_top5_cmd = cmd in {"/top5", "/nganhan", "/trunghan", "/daihan"}
    is_top5_nl = not symbols and any(
        k in ascii_low
        for k in (
            "top 5", "top5", "de xuat", "khuyen nghi", "co phieu tiem nang",
            "mua ma nao", "nen mua gi", "chon ma nao", "co phieu nao",
            "ngan han", "trung han", "dai han",
        )
    )
    if is_top5_cmd or is_top5_nl:
        if cmd == "/daihan" or "dai han" in ascii_low or "3 nam" in ascii_low:
            horizon = "long"
        elif cmd == "/trunghan" or "trung han" in ascii_low or "1 nam" in ascii_low:
            horizon = "medium"
        else:
            horizon = "short"

        if send_progress_fn:
            h_txt = "Ngắn hạn (3T)" if horizon == "short" else ("Trung hạn (1N)" if horizon == "medium" else "Dài hạn (3N)")
            send_progress_fn(f"⏳ Đang tổng hợp Top 5 VN100 {h_txt} từ cơ sở dữ liệu VNQuant...")

        if get_recommendations_fn is not None:
            payload = get_recommendations_fn(horizon)
        else:
            macro_snap = (
                get_macro_fn()
                if get_macro_fn is not None
                else get_macro_market_snapshot(cache_dir=cache_dir)
            )
            payload = recommend_top_stocks(
                horizon=horizon,
                top_k=5,
                config=BacktestConfig(initial_capital=100_000_000.0),
                watchlist_path=watchlist_path,
                cache_dir=cache_dir,
                macro_snapshot=macro_snap,
            )
        return format_recommendations_message([payload], app_url=app_url)

    # Symbol-specific intents
    if symbols:
        # 2-stock Comparison
        if len(symbols) >= 2 and (
            any(k in ascii_low for k in ("so sanh", " hay ", " vs ", "tot hon", "chon ma", "giua "))
            or len(symbols) == 2 and len(ascii_low.split()) <= 5
        ):
            s1, s2 = symbols[0], symbols[1]
            df1 = load_data_fn(s1, resolution="D", cache_dir=cache_dir)
            df2 = load_data_fn(s2, resolution="D", cache_dir=cache_dir)
            return _answer_compare_stocks(s1, df1, s2, df2, app_url)

        sym = symbols[0]
        df = load_data_fn(sym, resolution="D", cache_dir=cache_dir)
        if df is None or df.empty:
            return f"❌ Không tìm thấy dữ liệu lịch sử cho mã <b>{html.escape(sym)}</b> trên VNDirect."

        # Historical Pattern Analog
        if cmd in {"/dudoan", "/mauhinh"} or any(
            k in ascii_low for k in ("du doan", "mau hinh", "sap toi", "tuong tu", "du phong")
        ):
            return _answer_pattern_analog(sym, df, app_url)

        # Optimization & Buy/Sell Advice
        if cmd in {"/toiuu", "/mua"} or any(
            k in ascii_low
            for k in (
                "co nen mua", "nen mua", "khi nao mua", "khi nao ban", "toi uu",
                "chien luoc", "chi bao", "cat lo", "nav", "mua gia nao", "vung mua",
                "backtest", "phan tich", "hieu qua", "ty trong",
            )
        ):
            return _answer_optimize_stock(sym, df, app_url)

        # Default ticker query -> Live Price & Technical Snapshot
        return _answer_price_snapshot(sym, df, app_url)

    # Helpful fallback
    return (
        "🤔 Tôi chưa thấy mã cổ phiếu hoặc yêu cầu phân tích cụ thể trong câu hỏi của bạn.\n\n"
        "Tôi trả lời dựa trên <b>dữ liệu chứng khoán trực tiếp của VNQuant (VNDirect &amp; 100 mã VN100)</b>. "
        "Bạn hãy thử hỏi theo các mẫu sau:\n"
        "• <code>/top5</code> hoặc <i>\"Ngắn hạn nên mua mã nào?\"</i>\n"
        "• <code>/gia FPT</code> hoặc <i>\"Giá MWG hôm nay sao?\"</i>\n"
        "• <code>/toiuu HPG</code> hoặc <i>\"HPG có nên mua không?\"</i>\n"
        "• <code>/dudoan VCB</code> hoặc <i>\"Dự đoán VCB 20 phiên tới\"</i>\n"
        "• <i>\"So sánh FPT và TCB\"</i>"
    )


def process_telegram_update(
    update: dict[str, Any],
    *,
    bot_token: Optional[str] = None,
    allowed_chat_ids: Optional[set[str]] = None,
    get_recommendations_fn: Optional[Callable[[str], dict[str, Any]]] = None,
    get_macro_fn: Optional[Callable[[], dict[str, Any]]] = None,
    load_data_fn: Callable[..., pd.DataFrame] = load_data,
    scan_watchlist_fn: Callable[..., list[dict[str, Any]]] = scan_watchlist,
    cache_dir: Union[str, Path] = "data_cache",
    watchlist_path: Union[str, Path] = "watchlist.txt",
    app_url: str = "https://vnquant-hose.onrender.com",
    bot_username: Optional[str] = None,
) -> Optional[dict[str, Any]]:
    """Process one incoming Telegram Webhook update and send the database-grounded reply."""
    if not isinstance(update, dict):
        return None

    msg = update.get("message") or update.get("edited_message")
    if not isinstance(msg, dict):
        return None
    if (msg.get("from") or {}).get("is_bot"):
        return None

    raw_text = (msg.get("text") or "").strip()
    if not raw_text:
        return None

    chat = msg.get("chat") or {}
    chat_id = str(chat.get("id", "")).strip()
    chat_type = str(chat.get("type", "private")).lower()
    if not chat_id:
        return None

    # Enforce chat whitelist when configured so strangers cannot burn Render Free CPU
    if allowed_chat_ids is not None:
        allow_set = {str(x).strip() for x in allowed_chat_ids if str(x).strip()}
    else:
        _, env_chat = get_telegram_credentials(bot_token=bot_token)
        allow_set = {x.strip() for x in env_chat.split(",") if x.strip()} if env_chat else set()

    if allow_set and chat_id not in allow_set:
        return {"skipped": True, "reason": "unauthorized_chat", "chatId": chat_id}

    # In group chats, respond when explicitly called (/command, @bot mention, or reply to bot)
    clean_text = raw_text
    if chat_type in {"group", "supergroup"}:
        reply_is_bot = bool((msg.get("reply_to_message") or {}).get("from", {}).get("is_bot"))
        is_slash = clean_text.startswith("/")
        mention = f"@{bot_username.lower()}" if bot_username else ""
        has_mention = bool(mention and mention in clean_text.lower())
        if not (is_slash or has_mention or reply_is_bot):
            return {"skipped": True, "reason": "group_not_addressed", "chatId": chat_id}
        if mention:
            clean_text = re.sub(re.escape(mention), "", clean_text, flags=re.IGNORECASE).strip()

    send_telegram_chat_action(chat_id, action="typing", bot_token=bot_token)

    def _send_progress(txt: str) -> None:
        try:
            send_telegram_message(txt, bot_token=bot_token, chat_id=chat_id)
        except Exception:
            pass

    try:
        reply_html = generate_bot_reply(
            clean_text,
            get_recommendations_fn=get_recommendations_fn,
            get_macro_fn=get_macro_fn,
            load_data_fn=load_data_fn,
            scan_watchlist_fn=scan_watchlist_fn,
            cache_dir=cache_dir,
            watchlist_path=watchlist_path,
            app_url=app_url,
            send_progress_fn=_send_progress,
        )
    except Exception as exc:
        reply_html = f"⚠️ Có lỗi khi truy vấn dữ liệu VNQuant: <code>{html.escape(str(exc))}</code>"

    return send_telegram_message(reply_html, bot_token=bot_token, chat_id=chat_id)
