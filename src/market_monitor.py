from __future__ import annotations

import datetime as dt
import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Optional, Union

import numpy as np
import pandas as pd
import requests

from src.data_loader import load_data
from src.macro_market import HEADERS_JSON, get_macro_market_snapshot, get_symbol_sector_info

VN_TZ = dt.timezone(dt.timedelta(hours=7))

SSI_HEADERS = {
    **HEADERS_JSON,
    "Origin": "https://iboard.ssi.com.vn",
    "Referer": "https://iboard.ssi.com.vn/",
}

INDEX_SPECS: dict[str, dict[str, str]] = {
    "VNINDEX": {
        "key": "VNINDEX",
        "title": "Chỉ số VNINDEX",
        "exchange": "HOSE",
        "ssiIndexId": "VNINDEX",
        "ssiBoardUrl": "https://iboard-query.ssi.com.vn/stock/exchange/hose",
        "vndMarketCode": "VNINDEX",
        "vndChartSymbol": "VNINDEX",
    },
    "VN30": {
        "key": "VN30",
        "title": "Chỉ số VN30",
        "exchange": "HOSE",
        "ssiIndexId": "VN30",
        "ssiBoardUrl": "https://iboard-query.ssi.com.vn/stock/group/VN30",
        "vndMarketCode": "VN30",
        "vndChartSymbol": "VN30",
    },
    "HNXINDEX": {
        "key": "HNXINDEX",
        "title": "Chỉ số HNX-INDEX",
        "exchange": "HNX",
        "ssiIndexId": "HNXIndex",
        "ssiBoardUrl": "https://iboard-query.ssi.com.vn/stock/exchange/hnx",
        "vndMarketCode": "HNX",
        "vndChartSymbol": "HNXINDEX",
    },
    "UPCOM": {
        "key": "UPCOM",
        "title": "Chỉ số UPCOM",
        "exchange": "UPCOM",
        "ssiIndexId": "HNXUpcomIndex",
        "ssiBoardUrl": "https://iboard-query.ssi.com.vn/stock/exchange/upcom",
        "vndMarketCode": "UPCOM",
        "vndChartSymbol": "UPCOM",
    },
}

# Clean short display names for official VNDirect ICB Level-2 sectors
SHORT_SECTOR_NAMES: dict[str, str] = {
    "Ngân hàng": "Ngân hàng",
    "Bất động sản": "Bất động sản",
    "Thực phẩm & Đồ uống": "Thực phẩm & đồ uống",
    "Dịch vụ tài chính": "DV tài chính",
    "Tài nguyên": "Tài nguyên & Thép",
    "Xây dựng & Vật liệu": "Xây dựng & VLXD",
    "Hàng hóa và dịch vụ công nghiệp": "Công nghiệp & Vận tải",
    "Dịch vụ tiện ích": "Điện, nước & Tiện ích",
    "Hóa chất": "Hóa chất & Phân bón",
    "Dầu khí": "Dầu khí",
    "Công nghệ": "Công nghệ",
    "Dịch vụ bán lẻ": "Bán lẻ",
    "Đồ dùng cá nhân và đồ gia dụng": "Hàng tiêu dùng",
    "Y tế": "Y tế & Dược",
    "Bảo hiểm": "Bảo hiểm",
    "Du lịch & Giải trí": "Du lịch & Hàng không",
    "Viễn thông": "Viễn thông",
    "Ôtô & linh kiện phụ tùng": "Ôtô & Phụ tùng",
    "Phương tiện truyền thông": "Truyền thông",
}

MONITOR_CACHE_LOCK = threading.Lock()
MONITOR_CACHE: dict[str, tuple[float, dict[str, Any]]] = {}
MONITOR_TTL_SECONDS = 25.0

AVG20_CACHE: dict[str, tuple[float, float]] = {}
AVG20_TTL_SECONDS = 900.0

ICB_CACHE_LOCK = threading.Lock()
ICB_MAP_MEM: tuple[float, dict[str, str]] = (0.0, {})
ICB_TTL_SECONDS = 86_400.0


def _to_float(val: Any, default: float = 0.0) -> float:
    if val is None:
        return default
    if isinstance(val, (int, float)):
        return float(val)
    try:
        return float(str(val).replace(",", "").strip())
    except ValueError:
        return default


def fetch_icb_sector_map(
    cache_dir: Union[str, Path] = "data_cache",
    timeout: int = 8,
) -> dict[str, str]:
    """Fetch official VNDirect ICB Level-2 symbol -> sector map with 24h memory & disk cache."""
    global ICB_MAP_MEM
    now = time.monotonic()
    with ICB_CACHE_LOCK:
        if ICB_MAP_MEM[1] and (now - ICB_MAP_MEM[0]) < ICB_TTL_SECONDS:
            return ICB_MAP_MEM[1]

    cache_path = Path(cache_dir)
    cache_path.mkdir(parents=True, exist_ok=True)
    cache_file = cache_path / "icb_sector_map.json"
    if cache_file.exists() and (time.time() - cache_file.stat().st_mtime) < ICB_TTL_SECONDS:
        try:
            loaded = json.loads(cache_file.read_text(encoding="utf-8"))
            if isinstance(loaded, dict) and len(loaded) > 100:
                with ICB_CACHE_LOCK:
                    ICB_MAP_MEM = (now, loaded)
                return loaded
        except Exception:
            pass

    mapping: dict[str, str] = {}
    try:
        resp = requests.get(
            "https://api-finfo.vndirect.com.vn/v4/industry_classification",
            params={"q": "industryLevel:2", "size": 30},
            headers=HEADERS_JSON,
            timeout=timeout,
        )
        if resp.ok:
            for item in (resp.json().get("data") or []):
                raw_name = str(item.get("vietnameseName") or "").strip()
                short_name = SHORT_SECTOR_NAMES.get(raw_name, raw_name or "Khác")
                for sym in str(item.get("codeList") or "").split(","):
                    clean = sym.strip().upper()
                    if clean:
                        mapping[clean] = short_name
    except Exception:
        pass

    if mapping:
        try:
            cache_file.write_text(json.dumps(mapping, ensure_ascii=False), encoding="utf-8")
        except Exception:
            pass
        with ICB_CACHE_LOCK:
            ICB_MAP_MEM = (now, mapping)
    return mapping


def fetch_avg20_liquidity_bn(vnd_market_code: str, timeout: int = 8) -> float:
    """Fetch 20-session average matched value (in billion VND) excluding today's partial session."""
    now = time.monotonic()
    cached = AVG20_CACHE.get(vnd_market_code)
    if cached and (now - cached[0]) < AVG20_TTL_SECONDS:
        return cached[1]

    avg_bn = 0.0
    try:
        resp = requests.get(
            "https://api-finfo.vndirect.com.vn/v4/vnmarket_prices",
            params={"sort": "date", "q": f"code:{vnd_market_code}", "size": 25},
            headers=HEADERS_JSON,
            timeout=timeout,
        )
        if resp.ok:
            rows = resp.json().get("data") or []
            today_str = dt.datetime.now(VN_TZ).strftime("%Y-%m-%d")
            past_vals = [
                _to_float(r.get("nmValue")) / 1e9
                for r in rows
                if str(r.get("date") or "")[:10] < today_str and _to_float(r.get("nmValue")) > 0
            ][:20]
            if not past_vals:
                past_vals = [
                    _to_float(r.get("nmValue")) / 1e9
                    for r in rows
                    if _to_float(r.get("nmValue")) > 0
                ][:20]
            if past_vals:
                avg_bn = round(float(np.mean(past_vals)), 1)
    except Exception:
        pass

    if avg_bn > 0:
        AVG20_CACHE[vnd_market_code] = (now, avg_bn)
    return avg_bn


def compute_session_progress_ratio(now_vn: Optional[dt.datetime] = None) -> tuple[float, str]:
    """
    Return (progress_ratio in (0, 1], session_status_label) for VN equity trading hours:
    - Morning session: 09:00 -> 11:30 (150 minutes)
    - Lunch break: 11:30 -> 13:00 (150 / 255 = 58.8%)
    - Afternoon session: 13:00 -> 14:45 (105 minutes; total 255 minutes)
    Weekends / outside session return 1.0 (full session completed).
    """
    now = now_vn or dt.datetime.now(VN_TZ)
    if now.tzinfo is None:
        now = now.replace(tzinfo=VN_TZ)
    else:
        now = now.astimezone(VN_TZ)

    if now.weekday() >= 5:
        return 1.0, "Đóng cửa (Cuối tuần)"

    mins = now.hour * 60 + now.minute
    open_am = 9 * 60
    close_am = 11 * 60 + 30
    open_pm = 13 * 60
    close_pm = 14 * 60 + 45
    total_mins = 255.0

    if mins < open_am:
        return 1.0, "Trước giờ mở cửa"
    if mins < close_am:
        elapsed = max(12.0, float(mins - open_am))
        return min(1.0, elapsed / total_mins), "Đang giao dịch (Phiên sáng)"
    if mins < open_pm:
        return 150.0 / total_mins, "Nghỉ trưa"
    if mins < close_pm:
        elapsed = 150.0 + float(mins - open_pm)
        return min(1.0, elapsed / total_mins), "Đang giao dịch (Phiên chiều)"
    return 1.0, "Đóng cửa"


def _fetch_ssi_index(ssi_index_id: str, timeout: int = 8) -> dict[str, Any]:
    try:
        resp = requests.get(
            f"https://iboard-query.ssi.com.vn/exchange-index/{ssi_index_id}",
            headers=SSI_HEADERS,
            timeout=timeout,
        )
        if resp.ok:
            data = (resp.json() or {}).get("data")
            if isinstance(data, dict):
                return data
    except Exception:
        pass
    return {}


def _fetch_ssi_board(board_url: str, timeout: int = 10) -> list[dict[str, Any]]:
    try:
        resp = requests.get(board_url, headers=SSI_HEADERS, timeout=timeout)
        if resp.ok:
            rows = (resp.json() or {}).get("data")
            if isinstance(rows, list):
                return rows
    except Exception:
        pass
    return []


def aggregate_realtime_market_board(
    *,
    index_key: str,
    index_payload: dict[str, Any],
    board_rows: list[dict[str, Any]],
    sector_map: dict[str, str],
    avg20_bn: float = 0.0,
    now_vn: Optional[dt.datetime] = None,
) -> dict[str, Any]:
    """
    Aggregate realtime breadth, money flow distribution, Arms Index (TRIN),
    liquidity projection vs 20-day average, active buy/sell, foreign flow, and sector flow.
    """
    spec = INDEX_SPECS.get(index_key, INDEX_SPECS["VNINDEX"])

    adv = 0
    dec = 0
    unch = 0
    ceil_cnt = 0
    floor_cnt = 0

    adv_val_vnd = 0.0
    dec_val_vnd = 0.0
    unch_val_vnd = 0.0

    adv_vol = 0.0
    dec_vol = 0.0

    active_buy_vol = 0.0
    active_sell_vol = 0.0

    foreign_buy_vnd = 0.0
    foreign_sell_vnd = 0.0

    sector_acc: dict[str, dict[str, float]] = {}
    foreign_list: list[dict[str, Any]] = []
    active_list: list[dict[str, Any]] = []

    for row in board_rows or []:
        sym = str(row.get("stockSymbol") or "").strip().upper()
        if not sym:
            continue
        # Filter to equities (exclude covered warrants/ETFs/bonds where stockType is given and not 's')
        stype = str(row.get("stockType") or "").strip().lower()
        if stype and stype != "s":
            continue

        prior = _to_float(row.get("priorClosePrice") or row.get("refPrice"))
        matched = _to_float(row.get("matchedPrice"))
        ceil_px = _to_float(row.get("ceiling"))
        floor_px = _to_float(row.get("floor"))
        qty = _to_float(row.get("nmTotalTradedQty"))
        val_vnd = _to_float(row.get("nmTotalTradedValue"))
        if val_vnd <= 0 and qty > 0 and (matched > 0 or prior > 0):
            val_vnd = qty * (matched if matched > 0 else prior)

        px = matched if matched > 0 else prior
        if matched > 0 and prior > 0:
            chg_pct = ((matched - prior) / prior) * 100.0
        else:
            chg_pct = _to_float(row.get("priceChangePercent"))

        fb_vnd = _to_float(row.get("buyForeignValue"))
        fs_vnd = _to_float(row.get("sellForeignValue"))
        if fb_vnd <= 0 and px > 0:
            fb_vnd = _to_float(row.get("buyForeignQtty")) * px
        if fs_vnd <= 0 and px > 0:
            fs_vnd = _to_float(row.get("sellForeignQtty")) * px
        foreign_buy_vnd += fb_vnd
        foreign_sell_vnd += fs_vnd
        net_f_bn = round((fb_vnd - fs_vnd) / 1e9, 2)

        bu_vol = _to_float(row.get("stockBUVol"))
        sd_vol = _to_float(row.get("stockSDVol"))
        active_buy_vol += bu_vol
        active_sell_vol += sd_vol

        # Count stocks that actually traded (qty > 0 or val_vnd > 0) for breadth & money flow
        if qty > 0 or val_vnd > 0:
            if matched > prior + 1e-6:
                adv += 1
                adv_val_vnd += val_vnd
                adv_vol += qty
                if ceil_px > 0 and matched >= ceil_px - 1e-6:
                    ceil_cnt += 1
            elif matched < prior - 1e-6 and matched > 0:
                dec += 1
                dec_val_vnd += val_vnd
                dec_vol += qty
                if floor_px > 0 and matched <= floor_px + 1e-6:
                    floor_cnt += 1
            else:
                unch += 1
                unch_val_vnd += val_vnd

            # Sector aggregation
            sec = sector_map.get(sym)
            if not sec:
                sec_fb = get_symbol_sector_info(sym).get("sectorName", "Khác")
                sec = sec_fb if sec_fb != "Cổ phiếu HOSE" else "Khác"
            acc = sector_acc.setdefault(
                sec,
                {
                    "val_vnd": 0.0,
                    "w_chg": 0.0,
                    "adv": 0.0,
                    "dec": 0.0,
                    "unch": 0.0,
                    "f_net_vnd": 0.0,
                },
            )
            acc["val_vnd"] += val_vnd
            acc["w_chg"] += val_vnd * chg_pct
            acc["f_net_vnd"] += fb_vnd - fs_vnd
            if chg_pct > 0.01:
                acc["adv"] += 1
            elif chg_pct < -0.01:
                acc["dec"] += 1
            else:
                acc["unch"] += 1

            active_list.append(
                {
                    "symbol": sym,
                    "price": round(px, 2),
                    "changePct": round(chg_pct, 2),
                    "valueBn": round(val_vnd / 1e9, 2),
                    "foreignNetBn": net_f_bn,
                    "sector": sec,
                }
            )
            if abs(net_f_bn) >= 0.1:
                foreign_list.append(
                    {
                        "symbol": sym,
                        "price": round(px, 2),
                        "changePct": round(chg_pct, 2),
                        "netBn": net_f_bn,
                    }
                )

    # Prefer official SSI index counts if available and larger/consistent
    idx_adv = int(_to_float(index_payload.get("advances")))
    idx_dec = int(_to_float(index_payload.get("declines")))
    idx_unch = int(_to_float(index_payload.get("nochanges")))
    idx_ceil = int(_to_float(index_payload.get("ceiling")))
    idx_floor = int(_to_float(index_payload.get("floor")))

    use_adv = idx_adv if (idx_adv + idx_dec + idx_unch) > 0 else adv
    use_dec = idx_dec if (idx_adv + idx_dec + idx_unch) > 0 else dec
    use_unch = idx_unch if (idx_adv + idx_dec + idx_unch) > 0 else unch
    use_ceil = idx_ceil if (idx_adv + idx_dec + idx_unch) > 0 else ceil_cnt
    use_floor = idx_floor if (idx_adv + idx_dec + idx_unch) > 0 else floor_cnt
    total_traded_stocks = max(1, use_adv + use_dec + use_unch)

    adv_pct = round((use_adv / total_traded_stocks) * 100.0, 1)
    unch_pct = round((use_unch / total_traded_stocks) * 100.0, 1)
    dec_pct = round((use_dec / total_traded_stocks) * 100.0, 1)

    # Money flow distribution
    adv_bn = round(adv_val_vnd / 1e9, 1)
    unch_bn = round(unch_val_vnd / 1e9, 1)
    dec_bn = round(dec_val_vnd / 1e9, 1)
    board_matched_bn = round((adv_val_vnd + unch_val_vnd + dec_val_vnd) / 1e9, 1)

    idx_matched_bn = round(_to_float(index_payload.get("totalValue")) / 1e9, 1)
    idx_pt_bn = round(_to_float(index_payload.get("totalValuePT")) / 1e9, 1)
    idx_all_bn = round(_to_float(index_payload.get("allValue")) / 1e9, 1)

    total_matched_bn = idx_matched_bn if idx_matched_bn > 0 else board_matched_bn
    denom_mf = max(0.01, adv_bn + unch_bn + dec_bn)
    adv_val_pct = round((adv_bn / denom_mf) * 100.0, 1)
    unch_val_pct = round((unch_bn / denom_mf) * 100.0, 1)
    dec_val_pct = round((dec_bn / denom_mf) * 100.0, 1)

    avg_per_adv_bn = round(adv_bn / max(1, adv), 1)
    avg_per_dec_bn = round(dec_bn / max(1, dec), 1)

    # Arms Index (TRIN) = (Adv / Dec) / (AdvVol / DecVol)
    if adv > 0 and dec > 0 and adv_vol > 0 and dec_vol > 0:
        trin = round((adv / dec) / (adv_vol / dec_vol), 2)
    else:
        trin = 1.00

    if trin < 0.75:
        trin_label = "dòng tiền mua áp đảo"
        trin_tone = "bullish"
    elif trin <= 1.15:
        trin_label = "cân bằng"
        trin_tone = "neutral"
    else:
        trin_label = "áp lực bán cao"
        trin_tone = "bearish"

    # Sentiment assessment combining breadth + money flow
    if adv_pct >= 55.0 and adv_val_pct >= 52.0:
        sentiment_label = "Tích cực"
        sentiment_desc = "Bên mua chiếm ưu thế"
        sentiment_code = "bullish"
    elif dec_pct >= 50.0 and dec_val_pct >= 48.0:
        sentiment_label = "Tiêu cực"
        sentiment_desc = "Bên bán chiếm ưu thế"
        sentiment_code = "bearish"
    else:
        sentiment_label = "Trung lập"
        sentiment_desc = "Cung cầu giằng co cân bằng"
        sentiment_code = "neutral"

    # Liquidity projection vs 20-session average
    progress_ratio, session_status = compute_session_progress_ratio(now_vn)
    projected_bn = round(total_matched_bn / max(0.05, progress_ratio), 1) if total_matched_bn > 0 else 0.0
    projected_vs_avg_pct = (
        round(((projected_bn - avg20_bn) / avg20_bn) * 100.0, 1) if avg20_bn > 0 else 0.0
    )
    current_vs_avg_pct = (
        round((total_matched_bn / avg20_bn) * 100.0, 1) if avg20_bn > 0 else 0.0
    )

    # Sector Flow ranking
    total_sec_val = sum(v["val_vnd"] for v in sector_acc.values())
    sector_flow: list[dict[str, Any]] = []
    for sec_name, s_data in sector_acc.items():
        if s_data["val_vnd"] <= 0:
            continue
        share_pct = round((s_data["val_vnd"] / max(1.0, total_sec_val)) * 100.0, 1)
        w_chg = round(s_data["w_chg"] / max(1.0, s_data["val_vnd"]), 2)
        sector_flow.append(
            {
                "sector": sec_name,
                "valueBn": round(s_data["val_vnd"] / 1e9, 1),
                "sharePct": share_pct,
                "changePct": w_chg,
                "advancers": int(s_data["adv"]),
                "decliners": int(s_data["dec"]),
                "foreignNetBn": round(s_data["f_net_vnd"] / 1e9, 1),
            }
        )
    sector_flow.sort(key=lambda x: x["valueBn"], reverse=True)

    # Active buy/sell volume ratio
    bu_sd_total = active_buy_vol + active_sell_vol
    active_buy_pct = round((active_buy_vol / bu_sd_total) * 100.0, 1) if bu_sd_total > 0 else 50.0
    active_sell_pct = round(100.0 - active_buy_pct, 1)

    top_foreign_buy = sorted(
        [x for x in foreign_list if x["netBn"] > 0], key=lambda x: x["netBn"], reverse=True
    )[:5]
    top_foreign_sell = sorted(
        [x for x in foreign_list if x["netBn"] < 0], key=lambda x: x["netBn"]
    )[:5]
    top_value_stocks = sorted(active_list, key=lambda x: x["valueBn"], reverse=True)[:8]

    idx_val = _to_float(index_payload.get("indexValue"))
    prev_val = _to_float(index_payload.get("prevIndexValue"))
    idx_chg = _to_float(index_payload.get("change"))
    idx_chg_pct = _to_float(index_payload.get("changePercent"))
    if idx_val > 0 and prev_val > 0 and abs(idx_chg) < 1e-9:
        idx_chg = round(idx_val - prev_val, 2)
        idx_chg_pct = round((idx_chg / prev_val) * 100.0, 2)

    return {
        "indexKey": spec["key"],
        "title": spec["title"],
        "exchange": spec["exchange"],
        "sessionStatus": session_status,
        "index": {
            "value": round(idx_val, 2),
            "prevClose": round(prev_val, 2),
            "change": round(idx_chg, 2),
            "changePct": round(idx_chg_pct, 2),
            "open": round(_to_float(index_payload.get("chartOpen") or idx_val), 2),
            "high": round(_to_float(index_payload.get("chartHigh") or idx_val), 2),
            "low": round(_to_float(index_payload.get("chartLow") or idx_val), 2),
            "matchedQty": int(_to_float(index_payload.get("totalQtty"))),
            "ptQty": int(_to_float(index_payload.get("totalQttyPT"))),
            "allQty": int(_to_float(index_payload.get("allQty"))),
        },
        "sentiment": {
            "code": sentiment_code,
            "label": sentiment_label,
            "description": sentiment_desc,
        },
        "breadth": {
            "activeCount": use_adv + use_dec + use_unch,
            "advancers": use_adv,
            "unchanged": use_unch,
            "decliners": use_dec,
            "ceiling": use_ceil,
            "floor": use_floor,
            "advPct": adv_pct,
            "unchPct": unch_pct,
            "decPct": dec_pct,
        },
        "moneyFlow": {
            "matchedTotalBn": total_matched_bn,
            "advValueBn": adv_bn,
            "unchValueBn": unch_bn,
            "decValueBn": dec_bn,
            "advValPct": adv_val_pct,
            "unchValPct": unch_val_pct,
            "decValPct": dec_val_pct,
            "avgPerAdvBn": avg_per_adv_bn,
            "avgPerDecBn": avg_per_dec_bn,
            "trin": trin,
            "trinLabel": trin_label,
            "trinTone": trin_tone,
        },
        "liquidity": {
            "avg20Bn": avg20_bn,
            "matchedBn": total_matched_bn,
            "projectedBn": projected_bn,
            "projectedVsAvgPct": projected_vs_avg_pct,
            "currentVsAvgPct": current_vs_avg_pct,
            "putThroughBn": idx_pt_bn,
            "totalAllBn": idx_all_bn if idx_all_bn > 0 else round(total_matched_bn + idx_pt_bn, 1),
            "progressPct": round(progress_ratio * 100.0, 1),
        },
        "activeOrderFlow": {
            "buyVol": int(active_buy_vol),
            "sellVol": int(active_sell_vol),
            "buyPct": active_buy_pct,
            "sellPct": active_sell_pct,
        },
        "foreign": {
            "buyBn": round(foreign_buy_vnd / 1e9, 1),
            "sellBn": round(foreign_sell_vnd / 1e9, 1),
            "netBn": round((foreign_buy_vnd - foreign_sell_vnd) / 1e9, 1),
            "topBuy": top_foreign_buy,
            "topSell": top_foreign_sell,
        },
        "sectorFlow": sector_flow,
        "topValueStocks": top_value_stocks,
    }


def _build_index_chart_series(
    symbol: str,
    resolution: str,
    live_index: dict[str, Any],
    cache_dir: Union[str, Path],
) -> dict[str, Any]:
    """Load index OHLCV history, splice live intraday candle if newer, and compute EMA20/VolMA20/SupportZone."""
    res_code = resolution if resolution in {"D", "W", "60"} else "D"
    df = load_data(symbol=symbol, resolution=res_code, cache_dir=cache_dir)
    if df is None or df.empty:
        return {"bars": [], "ema20": [], "volMa20": [], "supportZone": None}

    ordered = df.sort_values("date").reset_index(drop=True)
    tail_n = 220 if res_code == "D" else (180 if res_code == "60" else 140)
    sub = ordered.tail(tail_n).copy().reset_index(drop=True)

    fmt_str = "%Y-%m-%d %H:%M" if res_code == "60" else "%Y-%m-%d"
    bars: list[dict[str, Any]] = []
    for row in sub.itertuples(index=False):
        d_str = pd.Timestamp(row.date).strftime(fmt_str)
        bars.append(
            {
                "date": d_str,
                "open": round(float(row.open), 2),
                "high": round(float(row.high), 2),
                "low": round(float(row.low), 2),
                "close": round(float(row.close), 2),
                "volume": round(float(row.volume), 0),
            }
        )

    # Update or append live intraday bar for Daily resolution
    live_val = float(live_index.get("value") or 0.0)
    if res_code == "D" and live_val > 0 and bars:
        today_str = dt.datetime.now(VN_TZ).strftime("%Y-%m-%d")
        l_open = float(live_index.get("open") or live_val)
        l_high = max(float(live_index.get("high") or live_val), live_val, l_open)
        l_low = min(float(live_index.get("low") or live_val), live_val, l_open)
        l_vol = float(live_index.get("allQty") or bars[-1]["volume"])
        if bars[-1]["date"] == today_str:
            bars[-1]["open"] = round(l_open, 2)
            bars[-1]["high"] = round(max(bars[-1]["high"], l_high), 2)
            bars[-1]["low"] = round(min(bars[-1]["low"], l_low), 2)
            bars[-1]["close"] = round(live_val, 2)
            if l_vol > 0:
                bars[-1]["volume"] = round(l_vol, 0)
        elif bars[-1]["date"] < today_str and dt.datetime.now(VN_TZ).weekday() < 5:
            bars.append(
                {
                    "date": today_str,
                    "open": round(l_open, 2),
                    "high": round(l_high, 2),
                    "low": round(l_low, 2),
                    "close": round(live_val, 2),
                    "volume": round(l_vol, 0),
                }
            )

    closes = pd.Series([b["close"] for b in bars], dtype=float)
    vols = pd.Series([b["volume"] for b in bars], dtype=float)
    ema20 = [round(float(v), 2) for v in closes.ewm(span=20, adjust=False).mean().tolist()]
    vol_ma20 = [round(float(v), 0) for v in vols.rolling(20, min_periods=1).mean().tolist()]

    # Nearest support/consolidation zone around recent 25-bar swing low
    recent_lows = [b["low"] for b in bars[-25:]] if len(bars) >= 5 else [b["low"] for b in bars]
    cur_px = bars[-1]["close"] if bars else 0.0
    zone_low = round(min(recent_lows) * 0.992, 2) if recent_lows else 0.0
    zone_high = round(max(min(recent_lows) * 1.018, cur_px * 1.008), 2) if recent_lows else 0.0

    return {
        "resolution": res_code,
        "bars": bars,
        "ema20": ema20,
        "volMa20": vol_ma20,
        "lastEma20": ema20[-1] if ema20 else None,
        "supportZone": {"low": zone_low, "high": zone_high} if zone_low > 0 else None,
    }


def get_realtime_market_monitor(
    *,
    index_key: str = "VNINDEX",
    resolution: str = "D",
    cache_dir: Union[str, Path] = "data_cache",
    force_refresh: bool = False,
) -> dict[str, Any]:
    """Fetch complete realtime market monitor payload (chart + breadth + money flow + TRIN + liquidity + sectors + news)."""
    idx_k = (index_key or "VNINDEX").strip().upper()
    if idx_k not in INDEX_SPECS:
        idx_k = "VNINDEX"
    res_k = (resolution or "D").strip().upper()
    if res_k not in {"D", "W", "60"}:
        res_k = "D"

    spec = INDEX_SPECS[idx_k]
    cache_key = f"{idx_k}:{res_k}:{Path(cache_dir).resolve()}"
    now_mono = time.monotonic()

    with MONITOR_CACHE_LOCK:
        if not force_refresh and cache_key in MONITOR_CACHE:
            ts, cached = MONITOR_CACHE[cache_key]
            if (now_mono - ts) < MONITOR_TTL_SECONDS:
                return cached

    t0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=5) as pool:
        fut_idx = pool.submit(_fetch_ssi_index, spec["ssiIndexId"])
        fut_board = pool.submit(_fetch_ssi_board, spec["ssiBoardUrl"])
        fut_icb = pool.submit(fetch_icb_sector_map, cache_dir)
        fut_avg20 = pool.submit(fetch_avg20_liquidity_bn, spec["vndMarketCode"])
        fut_macro = pool.submit(get_macro_market_snapshot, cache_dir, False)

        idx_payload = fut_idx.result()
        board_rows = fut_board.result()
        sector_map = fut_icb.result()
        avg20_bn = fut_avg20.result()
        macro_snap = fut_macro.result()

    board_summary = aggregate_realtime_market_board(
        index_key=idx_k,
        index_payload=idx_payload,
        board_rows=board_rows,
        sector_map=sector_map,
        avg20_bn=avg20_bn,
    )

    # Fallback index score from chart if SSI index endpoint temporarily unavailable
    chart_data = _build_index_chart_series(
        spec["vndChartSymbol"], res_k, board_summary["index"], cache_dir
    )
    if board_summary["index"]["value"] <= 0 and chart_data["bars"]:
        last_b = chart_data["bars"][-1]
        prev_b = chart_data["bars"][-2] if len(chart_data["bars"]) >= 2 else last_b
        chg = round(last_b["close"] - prev_b["close"], 2)
        chg_pct = round((chg / prev_b["close"]) * 100.0, 2) if prev_b["close"] > 0 else 0.0
        board_summary["index"].update(
            {
                "value": last_b["close"],
                "prevClose": prev_b["close"],
                "change": chg,
                "changePct": chg_pct,
                "open": last_b["open"],
                "high": last_b["high"],
                "low": last_b["low"],
            }
        )

    articles: list[dict[str, Any]] = []
    if isinstance(macro_snap, dict):
        raw_news = macro_snap.get("news")
        news_items = raw_news.get("items", []) if isinstance(raw_news, dict) else (raw_news or [])
        for item in list(news_items)[:8]:
            if not isinstance(item, dict):
                continue
            articles.append(
                {
                    "title": item.get("title", ""),
                    "source": item.get("source", "Thị trường"),
                    "link": item.get("link", ""),
                    "sentiment": item.get("sentiment", "Trung tính"),
                    "pubDate": item.get("pubDate", ""),
                }
            )
        raw_gov = macro_snap.get("govPolicy")
        gov_items = raw_gov.get("items", []) if isinstance(raw_gov, dict) else (raw_gov or [])
        for item in list(gov_items)[:4]:
            if not isinstance(item, dict):
                continue
            articles.append(
                {
                    "title": item.get("title", ""),
                    "source": item.get("source", "Chính sách"),
                    "link": item.get("link", ""),
                    "sentiment": item.get("sentiment", "Trung tính"),
                    "pubDate": item.get("pubDate", ""),
                }
            )

    updated_at = dt.datetime.now(VN_TZ).strftime("%H:%M:%S • %d/%m/%Y")
    elapsed_ms = int(round((time.perf_counter() - t0) * 1000))
    payload = {
        "updatedAt": updated_at,
        "elapsedMs": elapsed_ms,
        **board_summary,
        "chart": chart_data,
        "articles": articles,
    }
    with MONITOR_CACHE_LOCK:
        MONITOR_CACHE[cache_key] = (time.monotonic(), payload)
    return payload
