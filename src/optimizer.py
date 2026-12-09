from __future__ import annotations

import time
from typing import Any, Optional

import pandas as pd

from src.engine import BacktestConfig, BacktestEngine
from src.strategies import get_strategy

STRATEGY_LABELS = {
    "sma": "SMA Crossover",
    "ema_cross": "EMA Crossover",
    "rsi": "RSI Mean Reversion",
    "donchian": "Donchian Breakout",
    "trend_pullback": "Trend Pullback (SMA+RSI)",
    "bb_rsi": "Bollinger + RSI",
    "macd_trend": "MACD + Trend EMA",
    "ichimoku": "Ichimoku Cloud",
    "supertrend": "SuperTrend (ATR)",
    "stochastic": "Stochastic (%K/%D)",
    "adx_dmi": "ADX + DMI",
    "mfi": "MFI (Dòng tiền)",
    "cci": "CCI",
    "obv_trend": "OBV + EMA",
}

METRIC_LABELS = {
    "totalRet": "Tổng lợi nhuận (%)",
    "sharpe": "Sharpe Ratio (lợi nhuận / rủi ro)",
    "profitFactor": "Profit Factor (hệ số lãi/lỗ)",
    "calmar": "Calmar Ratio (CAGR / Max Drawdown)",
}


def _resolution_unit(resolution: str) -> tuple[str, str]:
    res = (resolution or "D").strip().upper()
    if res == "W":
        return "tuần", "khung Tuần"
    if res == "M":
        return "tháng", "khung Tháng"
    return "phiên", "khung Ngày"


def build_strategy_summary(
    row: dict[str, Any],
    *,
    symbol: str,
    resolution: str,
    start_date: str,
    end_date: str,
    benchmark: dict[str, Any],
    metric: str,
) -> dict[str, Any]:
    """Build a plain-Vietnamese explanation of the selected parameter set & trading rules."""
    strat_key = row["strategy"]
    strat_name = row.get("strategyName") or STRATEGY_LABELS.get(strat_key, strat_key)
    params = row.get("params") or {}
    params_label = row.get("paramsLabel", "")
    unit, frame_label = _resolution_unit(resolution)
    is_daily = (resolution or "D").strip().upper() == "D"
    metric_label = METRIC_LABELS.get(metric, METRIC_LABELS["totalRet"])

    total_ret = float(row.get("totalRet", 0.0))
    bh_ret = float((benchmark or {}).get("bhRet", 0.0))
    diff = total_ret - bh_ret
    diff_phrase = (
        f"vượt Buy & Hold +{diff:.2f}%"
        if diff >= 0
        else f"thấp hơn Buy & Hold {diff:.2f}%"
    )
    headline = (
        f"Phương án tối ưu nhất cho mã {symbol.upper()} ({frame_label}, {start_date} → {end_date}) "
        f"theo tiêu chí {metric_label} là chiến lược {strat_name} ({params_label}), "
        f"đạt {total_ret:+.2f}% ({diff_phrase} so với mức {bh_ret:+.2f}% của nắm giữ thụ động)."
    )

    buy_exec_note = (
        f"Tín hiệu chốt sau giờ đóng cửa và khớp mua tại giá Mở cửa {unit} kế tiếp "
        f"(làm tròn lô 100 cổ phiếu, bỏ qua nếu mở cửa chạm trần HOSE +7%)."
        if is_daily
        else f"Tín hiệu chốt sau giờ đóng cửa và khớp mua tại giá Mở cửa {unit} kế tiếp "
        f"(làm tròn lô 100 cổ phiếu)."
    )
    sell_exec_note = (
        f"Khớp bán tại giá Mở cửa {unit} kế tiếp khi hàng đã về tài khoản "
        f"(từ T+2.5 / phiên thứ 3 trở đi; nếu chạm sàn HOSE -7% sẽ đẩy sang phiên kế tiếp)."
        if is_daily
        else f"Khớp bán tại giá Mở cửa {unit} kế tiếp (từ cây nến kế tiếp trở đi)."
    )

    if strat_key == "sma":
        fast = int(params.get("fast", 10))
        slow = int(params.get("slow", 30))
        concept = (
            "Chiến lược bám xu hướng bằng hai đường trung bình giá: mua khi xu hướng ngắn hạn "
            "bứt lên trên xu hướng trung/dài hạn và bán khi xu hướng đảo chiều giảm."
        )
        param_details = [
            f"Trung bình nhanh (fast = {fast}): Giá đóng cửa trung bình {fast} {unit} gần nhất, phản ứng nhanh với nhịp tăng/giảm mới.",
            f"Trung bình chậm (slow = {slow}): Giá đóng cửa trung bình {slow} {unit} gần nhất, đại diện cho xu hướng nền chính.",
        ]
        buy_trigger = f"Đường SMA({fast}) cắt lên trên đường SMA({slow}) lúc đóng cửa."
        sell_trigger = f"Đường SMA({fast}) cắt xuống dưới đường SMA({slow}) lúc đóng cửa."
    elif strat_key == "rsi":
        period = int(params.get("period", 14))
        oversold = params.get("oversold", 30)
        overbought = params.get("overbought", 70)
        concept = (
            "Chiến lược bắt nhịp hồi (đảo chiều về giá trị cân bằng): mua khi cổ phiếu vừa thoát "
            "khỏi vùng bán tháo quá mức và chốt lời khi lực mua tăng nóng quay đầu hạ nhiệt."
        )
        param_details = [
            f"Chu kỳ RSI (period = {period}): Đo sức mạnh tăng/giảm giá trong {period} {unit} gần nhất (thang điểm 0–100).",
            f"Ngưỡng quá bán (oversold = {oversold}): Vùng giá bị bán quá đà; chờ RSI vượt lại trên {oversold} để xác nhận tạo đáy.",
            f"Ngưỡng quá mua (overbought = {overbought}): Vùng giá tăng nóng; chốt lời khi RSI từ trên {overbought} hạ xuống dưới ngưỡng này.",
        ]
        buy_trigger = f"Chỉ số RSI({period}) từ vùng quá bán ≤ {oversold} quay đầu vượt lên trên {oversold} lúc đóng cửa."
        sell_trigger = f"Chỉ số RSI({period}) từ vùng quá mua ≥ {overbought} quay đầu giảm xuống dưới {overbought} lúc đóng cửa."
    elif strat_key == "donchian":
        entry_p = int(params.get("entryPeriod", 20))
        exit_p = int(params.get("exitPeriod", 10))
        concept = (
            "Chiến lược đánh theo điểm bứt phá (Breakout): chỉ vào lệnh khi giá đóng cửa vượt đỉnh "
            "gần đây để đón sóng tăng mạnh và thoát ra khi giá thủng đáy ngắn hạn."
        )
        param_details = [
            f"Kênh vào lệnh (entryPeriod = {entry_p}): Mức giá cao nhất trong {entry_p} {unit} liền trước làm ngưỡng cản trên.",
            f"Kênh thoát lệnh (exitPeriod = {exit_p}): Mức giá thấp nhất trong {exit_p} {unit} liền trước làm ngưỡng bảo vệ lợi nhuận.",
        ]
        buy_trigger = f"Giá đóng cửa vượt lên trên đỉnh cao nhất của {entry_p} {unit} liền trước."
        sell_trigger = f"Giá đóng cửa giảm xuống dưới đáy thấp nhất của {exit_p} {unit} liền trước."
    elif strat_key == "trend_pullback":
        trend_p = int(params.get("trendPeriod", 100))
        rsi_p = int(params.get("rsiPeriod", 5))
        rsi_buy = params.get("rsiBuy", 30)
        exit_ma = int(params.get("exitMaPeriod", 10))
        concept = (
            "Chiến lược mua nhịp điều chỉnh trong xu hướng tăng (Pullback): chỉ mua khi cổ phiếu "
            "đang giữ xu hướng tăng dài hạn nhưng bị giảm ngắn hạn về vùng quá bán."
        )
        param_details = [
            f"Xu hướng chính (trendPeriod = {trend_p}): Đường SMA({trend_p}) {unit} dùng để xác nhận cổ phiếu vẫn đang trong xu hướng tăng.",
            f"RSI ngắn hạn (rsiPeriod = {rsi_p}): Đo lực bán điều chỉnh nhanh trong {rsi_p} {unit}.",
            f"Điểm mua nhịp chỉnh (rsiBuy = {rsi_buy}): Chỉ mua khi RSI({rsi_p}) giảm về ≤ {rsi_buy} nhưng giá vẫn trên SMA({trend_p}).",
            f"MA chốt lời (exitMaPeriod = {exit_ma}): Đường SMA({exit_ma}) {unit} làm mục tiêu chốt lời khi giá hồi phục lên trên.",
        ]
        buy_trigger = f"Giá đóng cửa nằm trên SMA({trend_p}) và RSI({rsi_p}) giảm về ≤ {rsi_buy}."
        sell_trigger = (
            f"Giá đóng cửa hồi vượt lên trên SMA({exit_ma}) để chốt lời, hoặc giảm quá 5% dưới SMA({trend_p}) để cắt lỗ."
        )
    elif strat_key == "bb_rsi":
        bb_p = int(params.get("bbPeriod", 20))
        bb_std = params.get("bbStd", 2.0)
        rsi_p = int(params.get("rsiPeriod", 14))
        rsi_buy = params.get("rsiBuy", 35)
        rsi_sell = params.get("rsiSell", 70)
        concept = (
            "Chiến lược kết hợp dải biên độ Bollinger Bands và RSI để mua ở vùng chiết khấu sâu "
            "khi giá chạm biên dưới và chốt lời khi giá chạm biên trên hoặc RSI quá mua."
        )
        param_details = [
            f"Chu kỳ Bollinger (bbPeriod = {bb_p}): Tính đường giá trung bình {bb_p} {unit} làm trục giữa.",
            f"Độ rộng dải (bbStd = {bb_std}σ): Độ lệch chuẩn xác định biên trên/dưới cách trục giữa {bb_std} lần độ biến động.",
            f"RSI({rsi_p}) mua/bán ({rsi_buy}/{rsi_sell}): Điều kiện lọc động lượng — mua khi RSI ≤ {rsi_buy}, bán khi RSI ≥ {rsi_sell}.",
        ]
        buy_trigger = f"Giá thấp nhất chạm hoặc thủng dải Bollinger dưới BB({bb_p}, {bb_std}σ) đồng thời RSI({rsi_p}) ≤ {rsi_buy}."
        sell_trigger = f"Giá đóng cửa chạm hoặc vượt dải Bollinger trên BB({bb_p}, {bb_std}σ) hoặc RSI({rsi_p}) ≥ {rsi_sell}."
    elif strat_key == "ema_cross":
        fast = int(params.get("fast", 9))
        slow = int(params.get("slow", 21))
        concept = (
            "Chiến lược giao cắt hai đường trung bình hàm mũ (EMA): đặt trọng số cao hơn cho các phiên "
            "gần nhất nên bắt nhịp đảo chiều nhanh hơn SMA truyền thống."
        )
        param_details = [
            f"EMA nhanh (fast = {fast}): Đường trung bình lũy thừa {fast} {unit} gần nhất, bám sát biến động ngắn hạn.",
            f"EMA chậm (slow = {slow}): Đường trung bình lũy thừa {slow} {unit} gần nhất, đại diện cho xu hướng chủ đạo.",
        ]
        buy_trigger = f"Đường EMA({fast}) cắt lên trên đường EMA({slow}) lúc đóng cửa."
        sell_trigger = f"Đường EMA({fast}) cắt xuống dưới đường EMA({slow}) lúc đóng cửa."
    elif strat_key == "ichimoku":
        tenkan = int(params.get("tenkan", 9))
        kijun = int(params.get("kijun", 26))
        senkou_b = int(params.get("senkouB", 52))
        concept = (
            "Hệ thống mây Ichimoku Kinko Hyo: nhìn toàn diện xu hướng, vùng hỗ trợ/kháng cự động "
            "(đám mây Kumo quá khứ chiếu tại hiện tại) và giao cắt Tenkan/Kijun."
        )
        param_details = [
            f"Tenkan-sen ({tenkan}): Trung bình đỉnh/đáy {tenkan} {unit}, đóng vai trò đường tín hiệu nhanh.",
            f"Kijun-sen ({kijun}): Trung bình đỉnh/đáy {kijun} {unit}, đường xu hướng chuẩn và mốc dịch chuyển đám mây Kumo.",
            f"Senkou Span B ({senkou_b}): Trung bình đỉnh/đáy {senkou_b} {unit}, tạo biên dài hạn cho đám mây Kumo.",
        ]
        buy_trigger = (
            f"Tenkan({tenkan}) cắt lên Kijun({kijun}) phía trên mây Kumo, hoặc giá đóng cửa vượt lên trên "
            f"mây Kumo khi Tenkan ≥ Kijun."
        )
        sell_trigger = f"Giá đóng cửa thủng xuống dưới mây Kumo, hoặc Tenkan({tenkan}) cắt xuống dưới Kijun({kijun})."
    elif strat_key == "supertrend":
        atr_p = int(params.get("atrPeriod", 10))
        mult = params.get("multiplier", 3.0)
        concept = (
            "Chiến lược bám xu hướng tự động điều chỉnh theo độ biến động ATR (Average True Range): "
            "giữ lệnh suốt sóng tăng và lập tức đảo chiều thoát vị thế khi giá gãy ngưỡng chặn ATR."
        )
        param_details = [
            f"Chu kỳ ATR (atrPeriod = {atr_p}): Đo biên độ dao động trung bình của giá trong {atr_p} {unit}.",
            f"Hệ số nhân (multiplier = {mult}): Khoảng cách nới rộng đường chặn lãi/lỗ bằng {mult} lần ATR để tránh nhiễu rung lắc.",
        ]
        buy_trigger = f"Giá đóng cửa vượt lên trên đường chặn giảm, kích hoạt SuperTrend({atr_p}, {mult}) chuyển sang xu hướng Tăng."
        sell_trigger = f"Giá đóng cửa gãy xuống dưới đường chặn tăng, khiến SuperTrend({atr_p}, {mult}) đảo chiều sang Giảm."
    elif strat_key == "stochastic":
        k_p = int(params.get("kPeriod", 14))
        d_p = int(params.get("dPeriod", 3))
        oversold = params.get("oversold", 20)
        overbought = params.get("overbought", 80)
        concept = (
            "Bộ dao động Stochastic (%K/%D) so sánh giá đóng cửa với biên độ đỉnh–đáy gần nhất để "
            "tìm điểm mua khi lực bán cạn kiệt ở vùng quá bán và chốt lời khi quá mua."
        )
        param_details = [
            f"Chu kỳ %K (kPeriod = {k_p}): Xác định vị trí tương đối của giá đóng cửa trong {k_p} {unit} gần nhất.",
            f"Đường làm mượt %D (dPeriod = {d_p}): Trung bình {d_p} {unit} của %K chậm để lọc tín hiệu nhiễu.",
            f"Vùng quá bán/quá mua ({oversold}/{overbought}): Ngưỡng vùng thấp ≤ {oversold} để canh mua và vùng cao ≥ {overbought} để canh bán.",
        ]
        buy_trigger = f"Đường %K cắt lên trên %D ngay sau khi ở vùng quá bán ≤ {oversold}."
        sell_trigger = f"Đường %K cắt xuống dưới %D ngay sau khi ở vùng quá mua ≥ {overbought}."
    elif strat_key == "adx_dmi":
        period = int(params.get("period", 14))
        adx_th = params.get("adxThreshold", 25)
        concept = (
            "Hệ thống ADX + DMI chỉ tham gia thị trường khi xu hướng đủ mạnh (ADX vượt ngưỡng) "
            "và phe mua (+DI) áp đảo phe bán (-DI), giúp tránh bị bào phí khi cổ phiếu đi ngang."
        )
        param_details = [
            f"Chu kỳ ADX/DMI (period = {period}): Đo sức mạnh xu hướng (ADX) và lực đẩy +DI / -DI trong {period} {unit}.",
            f"Ngưỡng xu hướng mạnh (adxThreshold = {adx_th}): Chỉ xác nhận sóng tăng khi ADX ≥ {adx_th}.",
        ]
        buy_trigger = f"Chỉ số ADX({period}) ≥ {adx_th} và phe mua +DI nằm trên phe bán -DI (vừa cắt lên hoặc vừa vượt ngưỡng ADX)."
        sell_trigger = f"Phe mua +DI cắt xuống dưới phe bán -DI lúc đóng cửa (phe bán lấy lại quyền kiểm soát)."
    elif strat_key == "mfi":
        period = int(params.get("period", 14))
        oversold = params.get("oversold", 20)
        overbought = params.get("overbought", 80)
        concept = (
            "Chỉ số Dòng tiền MFI (Money Flow Index — 'RSI có trọng số khối lượng') đo áp lực tiền thật "
            "chảy vào hay rút ra khỏi cổ phiếu qua cả giá và thanh khoản."
        )
        param_details = [
            f"Chu kỳ MFI (period = {period}): Tổng hợp dòng tiền dương/âm trong {period} {unit} gần nhất (thang 0–100).",
            f"Ngưỡng quá bán/quá mua ({oversold}/{overbought}): Vùng rút tiền cạn kiệt ≤ {oversold} và vùng hưng phấn cao ≥ {overbought}.",
        ]
        buy_trigger = f"Chỉ số MFI({period}) từ vùng quá bán ≤ {oversold} hồi phục vượt lên trên {oversold} lúc đóng cửa."
        sell_trigger = f"Chỉ số MFI({period}) từ vùng quá mua ≥ {overbought} quay đầu giảm xuống dưới {overbought} lúc đóng cửa."
    elif strat_key == "cci":
        period = int(params.get("period", 20))
        buy_lv = params.get("buyLevel", -100)
        sell_lv = params.get("sellLevel", 100)
        concept = (
            "Chỉ số CCI (Commodity Channel Index) đo mức độ lệch của giá hiện tại so với giá trị trung bình thống kê, "
            "giúp bắt nhịp hồi khi giá lệch âm quá sâu và chốt lời khi hưng phấn quá mức."
        )
        param_details = [
            f"Chu kỳ CCI (period = {period}): Tính giá trung bình điển hình (TP) và độ lệch chuẩn bình quân trong {period} {unit}.",
            f"Ngưỡng mua/bán ({buy_lv}/{sell_lv}): Cắt lên trên {buy_lv} báo hiệu thoát vùng bán quá đà; cắt xuống dưới {sell_lv} báo hiệu suy yếu.",
        ]
        buy_trigger = f"Chỉ số CCI({period}) từ vùng ≤ {buy_lv} cắt lên vượt ngưỡng {buy_lv} lúc đóng cửa."
        sell_trigger = f"Chỉ số CCI({period}) từ vùng ≥ {sell_lv} cắt xuống dưới ngưỡng {sell_lv} lúc đóng cửa."
    elif strat_key == "obv_trend":
        obv_ma = int(params.get("obvMaPeriod", 20))
        price_ma = int(params.get("priceMaPeriod", 20))
        concept = (
            "Chiến lược Khối lượng cân bằng OBV + EMA giá: xác nhận dòng tiền tích lũy thật sự đi cùng "
            "xu hướng giá tăng, hạn chế bẫy tăng giá thiếu thanh khoản (bull trap)."
        )
        param_details = [
            f"EMA của OBV (obvMaPeriod = {obv_ma}): Đường trung bình {obv_ma} {unit} của khối lượng tích lũy dòng tiền OBV.",
            f"EMA của giá (priceMaPeriod = {price_ma}): Đường trung bình {price_ma} {unit} xác nhận đồng thuận trên đồ thị giá.",
        ]
        buy_trigger = f"Cả OBV vượt trên EMA({obv_ma}) của OBV và giá đóng cửa vượt trên EMA({price_ma}) lúc đóng cửa."
        sell_trigger = f"Đồng thời OBV giảm xuống dưới EMA({obv_ma}) và giá đóng cửa thủng dưới EMA({price_ma})."
    else:  # macd_trend
        fast = int(params.get("fast", 12))
        slow = int(params.get("slow", 26))
        sig = int(params.get("signal", 9))
        trend_p = int(params.get("trendPeriod", 100))
        concept = (
            "Chiến lược kết hợp động lượng MACD và bộ lọc xu hướng dài hạn EMA nhằm bắt sóng tăng "
            "khi xung lực đảo chiều dương và hạn chế rủi ro sụt giảm mạnh (drawdown)."
        )
        param_details = [
            f"MACD nhanh/chậm ({fast}/{slow}): Đo chênh lệch giữa đường EMA({fast}) và EMA({slow}) {unit} để phát hiện thay đổi xung lực.",
            f"Đường tín hiệu (signal = {sig}): Đường EMA({sig}) làm mượt MACD; điểm cắt lên/xuống giữa MACD và Signal tạo tín hiệu giao dịch.",
            f"Bộ lọc xu hướng (trendPeriod = {trend_p}): Đường EMA({trend_p}) {unit} chỉ cho phép mở lệnh mua mới khi giá nằm trên xu hướng lớn.",
        ]
        buy_trigger = f"Đường MACD({fast}, {slow}) cắt lên trên đường Signal({sig}) lúc đóng cửa và giá đóng cửa nằm trên EMA({trend_p})."
        sell_trigger = f"Đường MACD({fast}, {slow}) cắt xuống dưới đường Signal({sig}) lúc đóng cửa."

    trade_count = int(row.get("tradeCount", 0))
    closed_count = int(row.get("closedCount", 0))
    win_count = int(row.get("winCount", 0))
    loss_count = int(row.get("lossCount", 0))
    open_count = int(row.get("openCount", 0))
    win_rate = float(row.get("winRate", 0.0))
    avg_hold = float(row.get("avgHoldingBars", 0.0))

    if trade_count == 0:
        trade_summary = (
            f"Trong giai đoạn {start_date} → {end_date}, cấu hình này không phát sinh lệnh mua nào "
            f"do điều kiện vào lệnh chưa được kích hoạt hoặc không đủ vốn mua tối thiểu 100 cổ phiếu."
        )
    else:
        parts: list[str] = [f"Đã thực hiện tổng cộng {trade_count} lệnh"]
        if closed_count > 0:
            parts.append(
                f"gồm {closed_count} lệnh đã chốt ({win_count} thắng, {loss_count} thua — tỷ lệ thắng {win_rate:.1f}%)"
            )
        if open_count > 0:
            parts.append(f"cùng {open_count} lệnh đang nắm giữ đến cuối kỳ")
        trade_summary = (
            ", ".join(parts)
            + f". Thời gian nắm giữ trung bình khoảng {avg_hold:.1f} {unit}/lệnh."
        )

    return {
        "headline": headline,
        "strategyConcept": concept,
        "paramDetails": param_details,
        "tradeSummary": trade_summary,
        "buyRule": f"{buy_trigger} {buy_exec_note}",
        "sellRule": f"{sell_trigger} {sell_exec_note}",
        "nextSignal": row.get("nextSignal", "GIỮ"),
    }


def build_param_grid(strategy_filter: str = "all") -> list[tuple[str, dict[str, Any], str]]:
    """Build curated parameter combinations across all 14 strategies (or one selected family)."""
    filt = (strategy_filter or "all").strip().lower()
    grid: list[tuple[str, dict[str, Any], str]] = []

    if filt in {"all", "sma"}:
        for fast in (5, 10, 20):
            for slow in (20, 50, 100):
                if fast < slow:
                    grid.append(("sma", {"fast": fast, "slow": slow}, f"SMA {fast}/{slow}"))

    if filt in {"all", "ema_cross"}:
        for fast in (5, 9, 12):
            for slow in (21, 50, 100):
                if fast < slow:
                    grid.append(("ema_cross", {"fast": fast, "slow": slow}, f"EMA {fast}/{slow}"))

    if filt in {"all", "rsi"}:
        for period in (7, 14):
            for oversold, overbought in ((25, 70), (30, 70), (30, 75), (35, 70)):
                grid.append(
                    (
                        "rsi",
                        {"period": period, "oversold": oversold, "overbought": overbought},
                        f"RSI({period}) {oversold}/{overbought}",
                    )
                )

    if filt in {"all", "donchian"}:
        for entry, exit_p in (
            (10, 5),
            (10, 10),
            (20, 10),
            (20, 20),
            (40, 10),
            (40, 20),
            (55, 10),
            (55, 20),
        ):
            grid.append(
                (
                    "donchian",
                    {"entryPeriod": entry, "exitPeriod": exit_p},
                    f"DC {entry}/{exit_p}",
                )
            )

    if filt in {"all", "trend_pullback"}:
        for trend_p in (50, 100, 150):
            for rsi_buy in (25, 30, 35):
                grid.append(
                    (
                        "trend_pullback",
                        {
                            "trendPeriod": trend_p,
                            "rsiPeriod": 5,
                            "rsiBuy": rsi_buy,
                            "exitMaPeriod": 10,
                        },
                        f"SMA{trend_p} + RSI(5)≤{rsi_buy} / Exit10",
                    )
                )

    if filt in {"all", "bb_rsi"}:
        for bb_std in (1.8, 2.0, 2.2):
            for rsi_buy, rsi_sell in ((30, 70), (35, 70), (40, 75)):
                grid.append(
                    (
                        "bb_rsi",
                        {
                            "bbPeriod": 20,
                            "bbStd": bb_std,
                            "rsiPeriod": 14,
                            "rsiBuy": rsi_buy,
                            "rsiSell": rsi_sell,
                        },
                        f"BB(20,{bb_std}σ) + RSI {rsi_buy}/{rsi_sell}",
                    )
                )

    if filt in {"all", "macd_trend"}:
        for fast, slow, sig in ((8, 17, 9), (12, 26, 9), (10, 20, 7)):
            for trend_p in (50, 100, 200):
                grid.append(
                    (
                        "macd_trend",
                        {
                            "fast": fast,
                            "slow": slow,
                            "signal": sig,
                            "trendPeriod": trend_p,
                        },
                        f"MACD({fast},{slow},{sig}) + EMA{trend_p}",
                    )
                )

    if filt in {"all", "ichimoku"}:
        for tenkan, kijun, senkou_b in (
            (7, 22, 44),
            (9, 26, 52),
            (9, 26, 44),
            (10, 30, 60),
            (6, 18, 36),
            (12, 26, 52),
        ):
            grid.append(
                (
                    "ichimoku",
                    {"tenkan": tenkan, "kijun": kijun, "senkouB": senkou_b},
                    f"Ichimoku {tenkan}/{kijun}/{senkou_b}",
                )
            )

    if filt in {"all", "supertrend"}:
        for atr_p in (7, 10, 14):
            for mult in (2.0, 2.5, 3.0):
                grid.append(
                    (
                        "supertrend",
                        {"atrPeriod": atr_p, "multiplier": mult},
                        f"SuperTrend({atr_p}, {mult}×ATR)",
                    )
                )

    if filt in {"all", "stochastic"}:
        for k_p in (9, 14, 21):
            for oversold, overbought in ((20, 80), (25, 75), (30, 70)):
                grid.append(
                    (
                        "stochastic",
                        {"kPeriod": k_p, "dPeriod": 3, "oversold": oversold, "overbought": overbought},
                        f"Stoch({k_p},3) {oversold}/{overbought}",
                    )
                )

    if filt in {"all", "adx_dmi"}:
        for period in (10, 14, 20):
            for adx_th in (20, 25, 30):
                grid.append(
                    (
                        "adx_dmi",
                        {"period": period, "adxThreshold": adx_th},
                        f"ADX({period}) ≥ {adx_th}",
                    )
                )

    if filt in {"all", "mfi"}:
        for period in (10, 14, 20):
            for oversold, overbought in ((20, 80), (25, 75), (30, 70)):
                grid.append(
                    (
                        "mfi",
                        {"period": period, "oversold": oversold, "overbought": overbought},
                        f"MFI({period}) {oversold}/{overbought}",
                    )
                )

    if filt in {"all", "cci"}:
        for period in (14, 20, 30):
            for buy_lv, sell_lv in ((-100, 100), (-120, 120), (-80, 100)):
                grid.append(
                    (
                        "cci",
                        {"period": period, "buyLevel": buy_lv, "sellLevel": sell_lv},
                        f"CCI({period}) {buy_lv}/{sell_lv}",
                    )
                )

    if filt in {"all", "obv_trend"}:
        for obv_ma in (10, 20, 30):
            for price_ma in (10, 20, 50):
                grid.append(
                    (
                        "obv_trend",
                        {"obvMaPeriod": obv_ma, "priceMaPeriod": price_ma},
                        f"OBV({obv_ma}) + EMA({price_ma})",
                    )
                )

    if not grid:
        raise ValueError(f"Không có cấu hình hợp lệ cho bộ lọc chiến lược: {strategy_filter!r}")
    return grid


def _metric_sort_key(row: dict[str, Any], metric: str) -> tuple[float, float, float, float]:
    val = float(row.get(metric, 0.0))
    return (
        val,
        float(row["totalRet"]),
        float(row["sharpe"]),
        -abs(float(row["maxDd"])),
    )


def run_strategy_analysis(
    df: pd.DataFrame,
    symbol: str = "FPT",
    resolution: str = "D",
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
    metric: str = "totalRet",
    strategy_filter: str = "all",
    min_trades: int = 1,
    top_n: int = 15,
    config: Optional[BacktestConfig] = None,
) -> dict[str, Any]:
    """
    Evaluate curated parameter grids across all 6 strategies to identify the highest-performing
    indicator & parameter configuration alongside Buy & Hold and 30% out-of-sample check.
    """
    t0 = time.perf_counter()
    if df.empty:
        raise ValueError("Dữ liệu đầu vào rỗng.")

    ordered = df.sort_values("date").reset_index(drop=True)
    date_strs = pd.to_datetime(ordered["date"]).dt.strftime("%Y-%m-%d")
    mask = pd.Series(True, index=ordered.index)
    if start_date:
        mask &= date_strs >= start_date
    if end_date:
        mask &= date_strs <= end_date

    window_dates = date_strs.loc[mask].reset_index(drop=True)
    if len(window_dates) < 5:
        raise ValueError("Khoảng ngày đã chọn không đủ dữ liệu để phân tích tối ưu (< 5 phiên).")

    matching_indices = ordered.index[mask]
    first_idx = int(matching_indices[0])
    last_idx = int(matching_indices[-1])
    start_slice = max(0, first_idx - 500)
    work_df = ordered.iloc[start_slice : last_idx + 1].reset_index(drop=True)
    work_dates = date_strs.iloc[start_slice : last_idx + 1].reset_index(drop=True)

    resolved_start = str(window_dates.iloc[0])
    resolved_end = str(window_dates.iloc[-1])
    oos_idx = max(0, int(len(window_dates) * 0.70))
    oos_start_date = str(window_dates.iloc[oos_idx]) if len(window_dates) - oos_idx >= 5 else resolved_start

    cfg = config or BacktestConfig(resolution=resolution)
    engine = BacktestEngine(cfg)
    grid = build_param_grid(strategy_filter)

    valid_metrics = {"totalRet", "sharpe", "profitFactor", "calmar"}
    sort_metric = metric if metric in valid_metrics else "totalRet"
    min_tr = max(0, int(min_trades))
    top_n = max(1, min(50, int(top_n)))

    all_rows: list[dict[str, Any]] = []
    benchmark: Optional[dict[str, Any]] = None

    for strat_key, params, label in grid:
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

        if benchmark is None:
            benchmark = {
                "bhRet": float(kpis["bhRet"]),
                "bhCagr": float(kpis["bhCagr"]),
                "bhMaxDd": float(kpis["bhMaxDd"]),
                "bhSharpe": float(kpis["bhSharpe"]),
            }

        cagr = float(kpis["cagr"])
        max_dd = float(kpis["maxDd"])
        calmar = round(cagr / abs(max_dd), 4) if max_dd < -0.5 else round(cagr, 4)
        trades = res["trades"]
        trade_count = len(trades)
        closed_trades = [t for t in trades if t.get("status") == "Đã đóng"]
        win_count = sum(1 for t in closed_trades if float(t.get("pnl", 0.0)) > 0)
        loss_count = len(closed_trades) - win_count
        open_count = trade_count - len(closed_trades)
        avg_holding_bars = (
            round(sum(int(t.get("holdingDays", 0)) for t in trades) / trade_count, 1)
            if trade_count > 0
            else 0.0
        )

        all_rows.append(
            {
                "strategy": strat_key,
                "strategyName": STRATEGY_LABELS.get(strat_key, strat.name),
                "params": params,
                "paramsLabel": label,
                "totalRet": round(float(kpis["totalRet"]), 2),
                "cagr": round(cagr, 2),
                "maxDd": round(max_dd, 2),
                "winRate": round(float(kpis["winRate"]), 1),
                "profitFactor": round(float(kpis["profitFactor"]), 2),
                "sharpe": round(float(kpis["sharpe"]), 2),
                "calmar": calmar,
                "totalFeesPaid": round(float(kpis["totalFeesPaid"]), 0),
                "closedCount": int(kpis["closedCount"]),
                "tradeCount": trade_count,
                "winCount": win_count,
                "lossCount": loss_count,
                "openCount": open_count,
                "avgHoldingBars": avg_holding_bars,
                "nextSignal": res.get("nextSignal", "GIỮ"),
            }
        )

    if not all_rows:
        raise ValueError("Không có kết quả backtest hợp lệ.")

    filtered = [r for r in all_rows if r["tradeCount"] >= min_tr]
    relaxed_min_trades = False
    if not filtered:
        filtered = all_rows
        relaxed_min_trades = True

    ranked = sorted(filtered, key=lambda r: _metric_sort_key(r, sort_metric), reverse=True)
    leaderboard: list[dict[str, Any]] = []

    for idx, row in enumerate(ranked[:top_n], start=1):
        strat = get_strategy(row["strategy"], row["params"])
        oos_res = engine.run(
            work_df,
            strat,
            start_date=oos_start_date,
            end_date=resolved_end,
            lightweight=True,
            precomputed_dates=work_dates,
        )
        oos_ret = float(oos_res["kpis"]["totalRet"]) if oos_res.get("kpis") else 0.0
        entry = {**row, "rank": idx, "oosRetPct": round(oos_ret, 2)}
        entry["summary"] = build_strategy_summary(
            entry,
            symbol=symbol,
            resolution=resolution,
            start_date=resolved_start,
            end_date=resolved_end,
            benchmark=benchmark or {},
            metric=sort_metric,
        )
        leaderboard.append(entry)

    # Best configuration per strategy family
    best_by_strat: dict[str, dict[str, Any]] = {}
    for row in ranked:
        sk = row["strategy"]
        if sk not in best_by_strat:
            best_by_strat[sk] = row

    by_strategy = sorted(
        best_by_strat.values(),
        key=lambda r: _metric_sort_key(r, sort_metric),
        reverse=True,
    )

    scatter_points = [
        {
            "strategy": r["strategy"],
            "strategyName": r["strategyName"],
            "paramsLabel": r["paramsLabel"],
            "totalRet": r["totalRet"],
            "maxDd": r["maxDd"],
            "sharpe": r["sharpe"],
            "winRate": r["winRate"],
            "tradeCount": r["tradeCount"],
        }
        for r in all_rows
    ]

    elapsed_ms = int(round((time.perf_counter() - t0) * 1000))
    return {
        "symbol": symbol.strip().upper(),
        "resolution": (resolution or "D").strip().upper(),
        "startDate": resolved_start,
        "endDate": resolved_end,
        "oosStartDate": oos_start_date,
        "metric": sort_metric,
        "strategyFilter": strategy_filter,
        "minTrades": min_tr,
        "relaxedMinTrades": relaxed_min_trades,
        "evaluatedCount": len(all_rows),
        "elapsedMs": elapsed_ms,
        "benchmark": benchmark,
        "best": leaderboard[0] if leaderboard else None,
        "byStrategy": by_strategy,
        "leaderboard": leaderboard,
        "scatterPoints": scatter_points,
    }
