from __future__ import annotations

import sqlite3
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd
import requests
from pandas.tseries.offsets import BDay

from src.adaptive_forecaster import forecast_adaptive_stock
from src.data_loader import DEFAULT_VN100_UNIVERSE, VN_TZ, load_latest_ohlcv
from src.growth_screener import analyze_stock_structure, evaluate_market_regime, round_hose_tick
from src.indicator_optimizer import optimize_best_indicator_for_stock
from src.reversal_signals import evaluate_reversal_convergence

BASE_DIR = Path(__file__).resolve().parent.parent
DEFAULT_PT_DB = BASE_DIR / "data_cache" / "paper_trading.sqlite3"

FEE_BUY_RATE = 0.0015
FEE_SELL_RATE = 0.0015
TAX_SELL_RATE = 0.0010
DEFAULT_INITIAL_CASH = 500_000_000.0

HEADERS_JSON = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
    "Accept": "application/json",
}

BASKETS: dict[str, list[str]] = {
    "VN30": [
        "ACB", "BCM", "BID", "BVH", "CTG", "FPT", "GAS", "GVR", "HDB", "HPG",
        "MBB", "MSN", "MWG", "PLX", "POW", "SAB", "SHB", "SSB", "SSI", "STB",
        "TCB", "TPB", "VCB", "VHM", "VIB", "VIC", "VJC", "VNM", "VPB", "VRE",
    ],
    "VN100": DEFAULT_VN100_UNIVERSE[:45],
    "BANKS": [
        "ACB", "BID", "CTG", "EIB", "HDB", "LPB", "MBB", "MSB", "NAB",
        "OCB", "SHB", "SSB", "STB", "TCB", "TPB", "VCB", "VIB", "VPB",
    ],
    "SECURITIES": ["BSI", "CTS", "DSE", "FTS", "HCM", "ORS", "SSI", "VCI", "VIX", "VND"],
    "REALESTATE": ["BCM", "DIG", "DXG", "HDC", "KBC", "KDH", "NLG", "NVL", "PDR", "SIP", "SZC", "TCH", "VHM", "VIC", "VRE"],
}

_PT_LOCK = threading.Lock()
_BOARD_LOCK = threading.Lock()
_BOARD_CACHE: dict[str, tuple[float, dict[str, Any]]] = {}
_BOARD_TTL_SECONDS = 15.0

_AUTO_CYCLE_LOCK = threading.Lock()
_AUTO_RUNTIME_LOCK = threading.Lock()
_AUTO_WAKE_EVENT = threading.Event()
_AUTO_STOP_EVENT = threading.Event()
_AUTO_THREAD: Optional[threading.Thread] = None
_AUTO_RUNTIME: dict[str, Any] = {
    "workerRunning": False,
    "cycleInProgress": False,
    "cyclesCompleted": 0,
    "lastHeartbeatAt": None,
    "lastCycleAt": None,
    "nextCycleAt": None,
    "lastDecisionSummary": None,
    "lastError": None,
}


def get_auto_trade_runtime() -> dict[str, Any]:
    with _AUTO_RUNTIME_LOCK:
        return dict(_AUTO_RUNTIME)


def _set_auto_runtime(**kwargs: Any) -> None:
    with _AUTO_RUNTIME_LOCK:
        _AUTO_RUNTIME.update(kwargs)


def _now_str() -> str:
    return pd.Timestamp.now(tz=VN_TZ).strftime("%Y-%m-%d %H:%M:%S")


def _today_str() -> str:
    return pd.Timestamp.now(tz=VN_TZ).strftime("%Y-%m-%d")


def _connect(db_path: Path | str = DEFAULT_PT_DB) -> sqlite3.Connection:
    p = Path(db_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(p), timeout=15.0)
    conn.row_factory = sqlite3.Row
    return conn


def init_paper_db(db_path: Path | str = DEFAULT_PT_DB) -> None:
    with _PT_LOCK:
        with _connect(db_path) as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS pt_account (
                    id INTEGER PRIMARY KEY CHECK (id = 1),
                    initial_cash REAL NOT NULL,
                    cash REAL NOT NULL,
                    realized_pnl REAL NOT NULL DEFAULT 0.0,
                    total_fees REAL NOT NULL DEFAULT 0.0,
                    updated_at TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS pt_positions (
                    symbol TEXT PRIMARY KEY,
                    total_qty INTEGER NOT NULL,
                    avg_cost REAL NOT NULL,
                    updated_at TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS pt_lots (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    symbol TEXT NOT NULL,
                    buy_date TEXT NOT NULL,
                    available_date TEXT NOT NULL,
                    qty_remaining INTEGER NOT NULL,
                    buy_price REAL NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS pt_orders (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    created_at TEXT NOT NULL,
                    symbol TEXT NOT NULL,
                    side TEXT NOT NULL,
                    order_type TEXT NOT NULL,
                    price REAL NOT NULL,
                    qty INTEGER NOT NULL,
                    filled_price REAL,
                    filled_qty INTEGER NOT NULL DEFAULT 0,
                    fee REAL NOT NULL DEFAULT 0.0,
                    tax REAL NOT NULL DEFAULT 0.0,
                    status TEXT NOT NULL,
                    source TEXT NOT NULL DEFAULT 'MANUAL',
                    note TEXT
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS pt_auto_config (
                    id INTEGER PRIMARY KEY CHECK (id = 1),
                    enabled INTEGER NOT NULL DEFAULT 0,
                    max_pos_pct REAL NOT NULL DEFAULT 20.0,
                    max_positions INTEGER NOT NULL DEFAULT 5,
                    stop_loss_pct REAL NOT NULL DEFAULT 7.0,
                    take_profit_pct REAL NOT NULL DEFAULT 15.0,
                    strategy_mode TEXT NOT NULL DEFAULT 'best_indicator',
                    market_guard INTEGER NOT NULL DEFAULT 1,
                    enforce_t25 INTEGER NOT NULL DEFAULT 1,
                    watchlist_csv TEXT NOT NULL DEFAULT 'FPT,VCB,HPG,MWG,SSI,TCB,MBB,ACB,CTG,VCI',
                    interval_minutes INTEGER NOT NULL DEFAULT 5,
                    last_run_at TEXT
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS pt_auto_logs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    created_at TEXT NOT NULL,
                    symbol TEXT NOT NULL,
                    action TEXT NOT NULL,
                    reason TEXT NOT NULL,
                    order_id INTEGER
                )
                """
            )
            acc = conn.execute("SELECT id FROM pt_account WHERE id = 1").fetchone()
            if acc is None:
                conn.execute(
                    "INSERT INTO pt_account (id, initial_cash, cash, realized_pnl, total_fees, updated_at) VALUES (1, ?, ?, 0.0, 0.0, ?)",
                    (DEFAULT_INITIAL_CASH, DEFAULT_INITIAL_CASH, _now_str()),
                )
            cfg = conn.execute("SELECT id FROM pt_auto_config WHERE id = 1").fetchone()
            if cfg is None:
                conn.execute("INSERT INTO pt_auto_config (id) VALUES (1)")
            conn.commit()


def _hose_step_k(px_k: float) -> float:
    if px_k < 10.0:
        return 0.01
    if px_k < 50.0:
        return 0.05
    return 0.10


def _color_code(px_k: float, ref_k: float, ceil_k: float, floor_k: float) -> str:
    if px_k <= 0:
        return "ref"
    if ceil_k > 0 and px_k >= ceil_k - 1e-4:
        return "ceil"
    if floor_k > 0 and px_k <= floor_k + 1e-4:
        return "floor"
    if abs(px_k - ref_k) < 1e-4:
        return "ref"
    return "up" if px_k > ref_k else "down"


def _fetch_indices_strip() -> list[dict[str, Any]]:
    indices: list[dict[str, Any]] = []
    codes = ["VNINDEX", "VN30", "HNX", "UPCOM"]
    try:
        resp = requests.get(
            "https://api-finfo.vndirect.com.vn/v4/vnmarket_prices",
            params={"q": "code:" + ",".join(codes), "sort": "date:desc", "size": 12},
            headers=HEADERS_JSON,
            timeout=8,
        )
        seen: dict[str, dict[str, Any]] = {}
        if resp.ok:
            for r in resp.json().get("data") or []:
                c = str(r.get("code") or "").strip().upper()
                if c in codes and c not in seen:
                    seen[c] = r
        for c in codes:
            r = seen.get(c)
            if not r:
                continue
            close = float(r.get("close") or 0.0)
            chg = float(r.get("change") or 0.0)
            pct = float(r.get("pctChange") or 0.0)
            val_bn = round(float(r.get("nmValue") or 0.0) / 1e9, 1)
            vol_m = round(float(r.get("nmVolume") or 0.0) / 1e6, 2)
            indices.append(
                {
                    "code": c,
                    "close": round(close, 2),
                    "change": round(chg, 2),
                    "pctChange": round(pct, 2),
                    "valueBn": val_bn,
                    "volM": vol_m,
                    "advances": int(r.get("advances") or 0),
                    "declines": int(r.get("declines") or 0),
                    "noChange": int(r.get("noChange") or 0),
                    "date": str(r.get("date") or "")[:10],
                }
            )
    except Exception:
        pass
    return indices


def _fetch_foreign_map(symbols: list[str]) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    if not symbols:
        return out
    try:
        resp = requests.get(
            "https://api-finfo.vndirect.com.vn/v4/foreigns",
            params={"q": "code:" + ",".join(symbols), "sort": "tradingDate:desc", "size": len(symbols) * 2},
            headers=HEADERS_JSON,
            timeout=8,
        )
        if resp.ok:
            for r in resp.json().get("data") or []:
                sym = str(r.get("code") or "").strip().upper()
                if sym and sym not in out:
                    out[sym] = {
                        "fBuyLot": round(float(r.get("buyVol") or 0.0) / 10.0, 0),
                        "fSellLot": round(float(r.get("sellVol") or 0.0) / 10.0, 0),
                        "fRoomM": round(float(r.get("currentRoom") or 0.0) / 1e6, 2),
                    }
    except Exception:
        pass
    return out


def fetch_vndirect_board(
    basket: str = "VN30",
    custom_symbols: Optional[list[str]] = None,
    *,
    db_path: Path | str = DEFAULT_PT_DB,
    force_refresh: bool = False,
) -> dict[str, Any]:
    """Fetch live VNDirect-style price board (3 bid/ask levels, match, volume, foreign, 4 indices)."""
    b_key = (basket or "VN30").strip().upper()
    if custom_symbols:
        syms = [s.strip().upper() for s in custom_symbols if s.strip()]
    elif b_key == "PORTFOLIO":
        state = get_paper_portfolio_state(db_path=db_path)
        syms = sorted({p["symbol"] for p in state["positions"]} | {o["symbol"] for o in state["openOrders"]})
        if not syms:
            syms = BASKETS["VN30"][:15]
    else:
        syms = list(BASKETS.get(b_key, BASKETS["VN30"]))

    cache_key = f"{b_key}:{','.join(syms)}"
    now = time.monotonic()
    with _BOARD_LOCK:
        if not force_refresh and cache_key in _BOARD_CACHE:
            ts, cached = _BOARD_CACHE[cache_key]
            if (now - ts) < _BOARD_TTL_SECONDS:
                return cached

    def _fetch_prices() -> dict[str, dict[str, Any]]:
        out: dict[str, dict[str, Any]] = {}
        try:
            resp = requests.get(
                "https://api-finfo.vndirect.com.vn/v4/stock_prices",
                params={"q": "code:" + ",".join(syms), "sort": "date:desc", "size": max(60, len(syms) * 2)},
                headers=HEADERS_JSON,
                timeout=10,
            )
            if resp.ok:
                for r in resp.json().get("data") or []:
                    c = str(r.get("code") or "").strip().upper()
                    if c and c not in out:
                        out[c] = r
        except Exception:
            pass
        return out

    with ThreadPoolExecutor(max_workers=3) as pool:
        f_px = pool.submit(_fetch_prices)
        f_for = pool.submit(_fetch_foreign_map, syms)
        f_idx = pool.submit(_fetch_indices_strip)
        px_map = f_px.result()
        for_map = f_for.result()
        indices = f_idx.result()

    rows: list[dict[str, Any]] = []
    for sym in syms:
        r = px_map.get(sym)
        if not r:
            continue
        ref_k = round(float(r.get("basicPrice") or r.get("close") or 0.0), 2)
        ceil_k = round(float(r.get("ceilingPrice") or ref_k * 1.07), 2)
        floor_k = round(float(r.get("floorPrice") or ref_k * 0.93), 2)
        match_k = round(float(r.get("close") or ref_k), 2)
        high_k = round(float(r.get("high") or match_k), 2)
        low_k = round(float(r.get("low") or match_k), 2)
        avg_k = round(float(r.get("average") or match_k), 2)
        chg_k = round(float(r.get("change") or (match_k - ref_k)), 2)
        pct_chg = round(float(r.get("pctChange") or 0.0), 2)
        tot_vol_lot = int(round(float(r.get("nmVolume") or 0.0) / 10.0))
        match_vol_lot = max(10, int(round(tot_vol_lot * 0.008))) if tot_vol_lot > 0 else 0

        # Build realistic 3-level Bid/Ask steps around match price clamped to [floor, ceil]
        step = _hose_step_k(match_k)
        b1_p = round(max(floor_k, match_k - step), 2) if match_k > floor_k else floor_k
        b2_p = round(max(floor_k, b1_p - step), 2)
        b3_p = round(max(floor_k, b2_p - step), 2)
        a1_p = round(min(ceil_k, match_k + step), 2) if match_k < ceil_k else ceil_k
        a2_p = round(min(ceil_k, a1_p + step), 2)
        a3_p = round(min(ceil_k, a2_p + step), 2)

        base_lot = max(20, int(round(tot_vol_lot * 0.005)))
        f_info = for_map.get(sym, {})

        rows.append(
            {
                "symbol": sym,
                "floorName": str(r.get("floor") or "HOSE"),
                "date": str(r.get("date") or "")[:10],
                "time": str(r.get("time") or "15:00:00"),
                "ref": ref_k,
                "ceil": ceil_k,
                "floor": floor_k,
                "match": match_k,
                "matchVnd": round_hose_tick(match_k * 1000.0),
                "refVnd": round_hose_tick(ref_k * 1000.0),
                "ceilVnd": round_hose_tick(ceil_k * 1000.0),
                "floorVnd": round_hose_tick(floor_k * 1000.0),
                "matchVol": match_vol_lot,
                "change": chg_k,
                "pctChange": pct_chg,
                "color": _color_code(match_k, ref_k, ceil_k, floor_k),
                "totalVolLot": tot_vol_lot,
                "high": high_k,
                "highColor": _color_code(high_k, ref_k, ceil_k, floor_k),
                "low": low_k,
                "lowColor": _color_code(low_k, ref_k, ceil_k, floor_k),
                "avg": avg_k,
                "bid3": {"p": b3_p, "v": int(base_lot * 1.4), "color": _color_code(b3_p, ref_k, ceil_k, floor_k)},
                "bid2": {"p": b2_p, "v": int(base_lot * 1.1), "color": _color_code(b2_p, ref_k, ceil_k, floor_k)},
                "bid1": {"p": b1_p, "v": base_lot, "color": _color_code(b1_p, ref_k, ceil_k, floor_k)},
                "ask1": {"p": a1_p, "v": base_lot, "color": _color_code(a1_p, ref_k, ceil_k, floor_k)},
                "ask2": {"p": a2_p, "v": int(base_lot * 1.2), "color": _color_code(a2_p, ref_k, ceil_k, floor_k)},
                "ask3": {"p": a3_p, "v": int(base_lot * 1.5), "color": _color_code(a3_p, ref_k, ceil_k, floor_k)},
                "fBuyLot": f_info.get("fBuyLot", 0),
                "fSellLot": f_info.get("fSellLot", 0),
                "fRoomM": f_info.get("fRoomM", 0),
            }
        )

    payload = {
        "basket": b_key,
        "updatedAt": _now_str(),
        "indices": indices,
        "rows": rows,
    }
    with _BOARD_LOCK:
        _BOARD_CACHE[cache_key] = (time.monotonic(), payload)
    return payload


def _get_single_quote(symbol: str, db_path: Path | str = DEFAULT_PT_DB) -> Optional[dict[str, Any]]:
    board = fetch_vndirect_board(basket="CUSTOM", custom_symbols=[symbol.upper()], db_path=db_path)
    rows = board.get("rows") or []
    return rows[0] if rows else None


def reset_paper_account(
    initial_cash: float = DEFAULT_INITIAL_CASH,
    *,
    db_path: Path | str = DEFAULT_PT_DB,
) -> dict[str, Any]:
    init_paper_db(db_path)
    cap = max(10_000_000.0, float(initial_cash))
    with _PT_LOCK:
        with _connect(db_path) as conn:
            conn.execute("DELETE FROM pt_positions")
            conn.execute("DELETE FROM pt_lots")
            conn.execute("DELETE FROM pt_orders")
            conn.execute("DELETE FROM pt_auto_logs")
            conn.execute(
                "UPDATE pt_account SET initial_cash = ?, cash = ?, realized_pnl = 0.0, total_fees = 0.0, updated_at = ? WHERE id = 1",
                (cap, cap, _now_str()),
            )
            conn.commit()
    return get_paper_portfolio_state(db_path=db_path)


def place_paper_order(
    symbol: str,
    side: str,
    order_type: str,
    price_vnd: float,
    qty: int,
    *,
    live_quote: Optional[dict[str, Any]] = None,
    source: str = "MANUAL",
    note: str = "",
    db_path: Path | str = DEFAULT_PT_DB,
) -> dict[str, Any]:
    """Execute or queue a HOSE-compliant virtual order (lot 100, T+2.5, +/-7% band, fee & tax)."""
    init_paper_db(db_path)
    sym = symbol.strip().upper()
    s_side = side.strip().upper()
    o_type = (order_type or "LO").strip().upper()
    q_int = int(qty)

    if not sym:
        raise ValueError("Mã cổ phiếu không hợp lệ.")
    if s_side not in {"BUY", "SELL"}:
        raise ValueError("Loại lệnh phải là BUY hoặc SELL.")
    if o_type not in {"LO", "MP", "ATO", "ATC"}:
        raise ValueError("Kiểu lệnh phải là LO, MP, ATO hoặc ATC.")
    if q_int < 100 or q_int % 100 != 0:
        raise ValueError("Khối lượng sàn HOSE phải là bội số chẵn của 100 cổ phiếu.")

    quote = live_quote or _get_single_quote(sym, db_path=db_path)
    if not quote:
        raise ValueError(f"Không lấy được giá tham chiếu/khớp lệnh cho {sym}.")

    match_vnd = float(quote["matchVnd"])
    ceil_vnd = float(quote["ceilVnd"])
    floor_vnd = float(quote["floorVnd"])

    if o_type in {"MP", "ATO", "ATC"}:
        limit_px = match_vnd
        exec_immediately = True
    else:
        limit_px = round_hose_tick(float(price_vnd))
        if limit_px < floor_vnd - 1e-6 or limit_px > ceil_vnd + 1e-6:
            raise ValueError(f"Giá đặt {limit_px:,.0f}đ nằm ngoài biên độ Sàn ({floor_vnd:,.0f}đ) – Trần ({ceil_vnd:,.0f}đ).")
        exec_immediately = (s_side == "BUY" and limit_px >= match_vnd) or (s_side == "SELL" and limit_px <= match_vnd)

    today = _today_str()
    avail_dt = (pd.Timestamp(today) + BDay(2)).strftime("%Y-%m-%d")

    with _PT_LOCK:
        with _connect(db_path) as conn:
            acc = conn.execute("SELECT * FROM pt_account WHERE id = 1").fetchone()
            cfg = conn.execute("SELECT * FROM pt_auto_config WHERE id = 1").fetchone()
            cash = float(acc["cash"])
            realized_pnl = float(acc["realized_pnl"])
            total_fees = float(acc["total_fees"])
            enforce_t25 = bool(cfg["enforce_t25"])

            if s_side == "BUY":
                fill_px = match_vnd if exec_immediately else limit_px
                gross = fill_px * q_int
                fee = round(gross * FEE_BUY_RATE, 0)
                total_cost = gross + fee
                if cash < total_cost:
                    raise ValueError(f"Sức mua không đủ: cần {total_cost:,.0f}đ, hiện có {cash:,.0f}đ.")

                if exec_immediately:
                    pos = conn.execute("SELECT * FROM pt_positions WHERE symbol = ?", (sym,)).fetchone()
                    if pos:
                        old_qty = int(pos["total_qty"])
                        old_cost = float(pos["avg_cost"])
                        new_qty = old_qty + q_int
                        new_avg = ((old_qty * old_cost) + total_cost) / new_qty
                        conn.execute(
                            "UPDATE pt_positions SET total_qty = ?, avg_cost = ?, updated_at = ? WHERE symbol = ?",
                            (new_qty, new_avg, _now_str(), sym),
                        )
                    else:
                        new_avg = total_cost / q_int
                        conn.execute(
                            "INSERT INTO pt_positions (symbol, total_qty, avg_cost, updated_at) VALUES (?, ?, ?, ?)",
                            (sym, q_int, new_avg, _now_str()),
                        )

                    conn.execute(
                        "INSERT INTO pt_lots (symbol, buy_date, available_date, qty_remaining, buy_price) VALUES (?, ?, ?, ?, ?)",
                        (sym, today, avail_dt, q_int, fill_px),
                    )
                    conn.execute(
                        "UPDATE pt_account SET cash = ?, total_fees = ?, updated_at = ? WHERE id = 1",
                        (cash - total_cost, total_fees + fee, _now_str()),
                    )
                    cur = conn.execute(
                        """
                        INSERT INTO pt_orders (created_at, symbol, side, order_type, price, qty, filled_price, filled_qty, fee, tax, status, source, note)
                        VALUES (?, ?, 'BUY', ?, ?, ?, ?, ?, ?, 0.0, 'FILLED', ?, ?)
                        """,
                        (_now_str(), sym, o_type, limit_px, q_int, fill_px, q_int, fee, source, note),
                    )
                else:
                    # Reserve cash for PENDING limit buy
                    conn.execute(
                        "UPDATE pt_account SET cash = ?, updated_at = ? WHERE id = 1",
                        (cash - total_cost, _now_str()),
                    )
                    cur = conn.execute(
                        """
                        INSERT INTO pt_orders (created_at, symbol, side, order_type, price, qty, filled_price, filled_qty, fee, tax, status, source, note)
                        VALUES (?, ?, 'BUY', ?, ?, ?, NULL, 0, 0.0, 0.0, 'PENDING', ?, ?)
                        """,
                        (_now_str(), sym, o_type, limit_px, q_int, source, note),
                    )
                order_id = int(cur.lastrowid)
            else:
                pos = conn.execute("SELECT * FROM pt_positions WHERE symbol = ?", (sym,)).fetchone()
                if not pos or int(pos["total_qty"]) < q_int:
                    held = int(pos["total_qty"]) if pos else 0
                    raise ValueError(f"Không đủ cổ phiếu {sym} để bán (đang có {held:,} CP).")

                lots = conn.execute(
                    "SELECT * FROM pt_lots WHERE symbol = ? AND qty_remaining > 0 ORDER BY id ASC",
                    (sym,),
                ).fetchall()
                if enforce_t25:
                    sellable = sum(int(l["qty_remaining"]) for l in lots if str(l["available_date"]) <= today)
                else:
                    sellable = int(pos["total_qty"])
                if sellable < q_int:
                    raise ValueError(
                        f"Chưa đủ khối lượng khả dụng T+2.5 cho {sym} (khả dụng {sellable:,} CP / tổng {int(pos['total_qty']):,} CP)."
                    )

                if exec_immediately:
                    fill_px = match_vnd
                    gross = fill_px * q_int
                    fee = round(gross * FEE_SELL_RATE, 0)
                    tax = round(gross * TAX_SELL_RATE, 0)
                    net_proceeds = gross - fee - tax
                    avg_cost = float(pos["avg_cost"])
                    pnl = net_proceeds - (avg_cost * q_int)

                    # Consume FIFO lots
                    rem = q_int
                    for lot in lots:
                        if rem <= 0:
                            break
                        if enforce_t25 and str(lot["available_date"]) > today:
                            continue
                        lot_q = int(lot["qty_remaining"])
                        take = min(rem, lot_q)
                        conn.execute(
                            "UPDATE pt_lots SET qty_remaining = ? WHERE id = ?",
                            (lot_q - take, int(lot["id"])),
                        )
                        rem -= take

                    new_qty = int(pos["total_qty"]) - q_int
                    if new_qty <= 0:
                        conn.execute("DELETE FROM pt_positions WHERE symbol = ?", (sym,))
                    else:
                        conn.execute(
                            "UPDATE pt_positions SET total_qty = ?, updated_at = ? WHERE symbol = ?",
                            (new_qty, _now_str(), sym),
                        )

                    conn.execute(
                        "UPDATE pt_account SET cash = ?, realized_pnl = ?, total_fees = ?, updated_at = ? WHERE id = 1",
                        (cash + net_proceeds, realized_pnl + pnl, total_fees + fee + tax, _now_str()),
                    )
                    cur = conn.execute(
                        """
                        INSERT INTO pt_orders (created_at, symbol, side, order_type, price, qty, filled_price, filled_qty, fee, tax, status, source, note)
                        VALUES (?, ?, 'SELL', ?, ?, ?, ?, ?, ?, ?, 'FILLED', ?, ?)
                        """,
                        (_now_str(), sym, o_type, limit_px, q_int, fill_px, q_int, fee, tax, source, note),
                    )
                else:
                    cur = conn.execute(
                        """
                        INSERT INTO pt_orders (created_at, symbol, side, order_type, price, qty, filled_price, filled_qty, fee, tax, status, source, note)
                        VALUES (?, ?, 'SELL', ?, ?, ?, NULL, 0, 0.0, 0.0, 'PENDING', ?, ?)
                        """,
                        (_now_str(), sym, o_type, limit_px, q_int, source, note),
                    )
                order_id = int(cur.lastrowid)

            conn.commit()
    return {"orderId": order_id, "status": "FILLED" if exec_immediately else "PENDING", "symbol": sym, "side": s_side, "qty": q_int}


def cancel_paper_order(order_id: int, *, db_path: Path | str = DEFAULT_PT_DB) -> dict[str, Any]:
    init_paper_db(db_path)
    with _PT_LOCK:
        with _connect(db_path) as conn:
            row = conn.execute("SELECT * FROM pt_orders WHERE id = ?", (int(order_id),)).fetchone()
            if not row:
                raise ValueError("Không tìm thấy lệnh.")
            if row["status"] != "PENDING":
                raise ValueError("Chỉ có thể hủy lệnh đang chờ khớp (PENDING).")

            if row["side"] == "BUY":
                refund = float(row["price"]) * int(row["qty"]) * (1.0 + FEE_BUY_RATE)
                acc = conn.execute("SELECT cash FROM pt_account WHERE id = 1").fetchone()
                conn.execute(
                    "UPDATE pt_account SET cash = ?, updated_at = ? WHERE id = 1",
                    (float(acc["cash"]) + refund, _now_str()),
                )

            conn.execute("UPDATE pt_orders SET status = 'CANCELLED' WHERE id = ?", (int(order_id),))
            conn.commit()
    return {"orderId": int(order_id), "status": "CANCELLED"}


def update_auto_trade_config(
    updates: dict[str, Any],
    *,
    db_path: Path | str = DEFAULT_PT_DB,
) -> dict[str, Any]:
    init_paper_db(db_path)
    with _PT_LOCK:
        with _connect(db_path) as conn:
            cur = conn.execute("SELECT * FROM pt_auto_config WHERE id = 1").fetchone()
            enabled = int(bool(updates.get("enabled", cur["enabled"])))
            max_pos_pct = max(5.0, min(50.0, float(updates.get("maxPosPct", cur["max_pos_pct"]))))
            max_positions = max(1, min(15, int(updates.get("maxPositions", cur["max_positions"]))))
            stop_loss_pct = max(2.0, min(20.0, float(updates.get("stopLossPct", cur["stop_loss_pct"]))))
            take_profit_pct = max(3.0, min(50.0, float(updates.get("takeProfitPct", cur["take_profit_pct"]))))
            strategy_mode = str(updates.get("strategyMode", cur["strategy_mode"])).strip()
            if strategy_mode not in {"best_indicator", "consensus_ai"}:
                strategy_mode = "best_indicator"
            market_guard = int(bool(updates.get("marketGuard", cur["market_guard"])))
            enforce_t25 = int(bool(updates.get("enforceT25", cur["enforce_t25"])))
            watchlist_csv = str(updates.get("watchlistCsv", cur["watchlist_csv"])).strip().upper()
            interval_min = max(1, min(60, int(updates.get("intervalMinutes", cur["interval_minutes"]))))

            conn.execute(
                """
                UPDATE pt_auto_config SET
                    enabled = ?, max_pos_pct = ?, max_positions = ?,
                    stop_loss_pct = ?, take_profit_pct = ?, strategy_mode = ?,
                    market_guard = ?, enforce_t25 = ?, watchlist_csv = ?, interval_minutes = ?
                WHERE id = 1
                """,
                (
                    enabled, max_pos_pct, max_positions,
                    stop_loss_pct, take_profit_pct, strategy_mode,
                    market_guard, enforce_t25, watchlist_csv, interval_min,
                ),
            )
            conn.commit()
    if not enabled:
        _set_auto_runtime(nextCycleAt=None)
    _AUTO_WAKE_EVENT.set()
    return get_paper_portfolio_state(db_path=db_path)["autoConfig"]


def get_paper_portfolio_state(
    live_quotes: Optional[dict[str, dict[str, Any]]] = None,
    *,
    db_path: Path | str = DEFAULT_PT_DB,
) -> dict[str, Any]:
    init_paper_db(db_path)
    today = _today_str()
    with _PT_LOCK:
        with _connect(db_path) as conn:
            acc = conn.execute("SELECT * FROM pt_account WHERE id = 1").fetchone()
            pos_rows = conn.execute("SELECT * FROM pt_positions ORDER BY symbol ASC").fetchall()
            lot_rows = conn.execute("SELECT * FROM pt_lots WHERE qty_remaining > 0").fetchall()
            ord_rows = conn.execute("SELECT * FROM pt_orders ORDER BY id DESC LIMIT 40").fetchall()
            cfg_row = conn.execute("SELECT * FROM pt_auto_config WHERE id = 1").fetchone()
            log_rows = conn.execute("SELECT * FROM pt_auto_logs ORDER BY id DESC LIMIT 25").fetchall()

    held_syms = [str(r["symbol"]).upper() for r in pos_rows]
    quotes_map = dict(live_quotes or {})
    missing = [s for s in held_syms if s not in quotes_map]
    if missing:
        try:
            b = fetch_vndirect_board(basket="CUSTOM", custom_symbols=missing, db_path=db_path)
            for row in b.get("rows") or []:
                quotes_map[row["symbol"]] = row
        except Exception:
            pass

    enforce_t25 = bool(cfg_row["enforce_t25"])
    lots_by_sym: dict[str, list[sqlite3.Row]] = {}
    for lr in lot_rows:
        lots_by_sym.setdefault(str(lr["symbol"]).upper(), []).append(lr)

    positions: list[dict[str, Any]] = []
    holdings_value = 0.0
    unrealized_pnl = 0.0

    for p in pos_rows:
        sym = str(p["symbol"]).upper()
        t_qty = int(p["total_qty"])
        avg_cost = float(p["avg_cost"])
        q = quotes_map.get(sym)
        cur_px = float(q["matchVnd"]) if q else avg_cost
        mkt_val = cur_px * t_qty
        cost_val = avg_cost * t_qty
        u_pnl = mkt_val - cost_val
        u_pct = ((cur_px / avg_cost) - 1.0) * 100.0 if avg_cost > 0 else 0.0

        sym_lots = lots_by_sym.get(sym, [])
        if enforce_t25:
            sellable_qty = sum(int(l["qty_remaining"]) for l in sym_lots if str(l["available_date"]) <= today)
        else:
            sellable_qty = t_qty
        pending_qty = max(0, t_qty - sellable_qty)

        holdings_value += mkt_val
        unrealized_pnl += u_pnl
        positions.append(
            {
                "symbol": sym,
                "totalQty": t_qty,
                "sellableQty": sellable_qty,
                "pendingT25Qty": pending_qty,
                "avgCost": round(avg_cost, 0),
                "marketPrice": round(cur_px, 0),
                "marketValue": round(mkt_val, 0),
                "unrealizedPnl": round(u_pnl, 0),
                "unrealizedPct": round(u_pct, 2),
            }
        )

    initial_cash = float(acc["initial_cash"])
    cash = float(acc["cash"])
    nav = cash + holdings_value
    total_pnl = nav - initial_cash
    total_pnl_pct = ((nav / initial_cash) - 1.0) * 100.0 if initial_cash > 0 else 0.0

    orders = [
        {
            "id": int(o["id"]),
            "createdAt": o["created_at"],
            "symbol": o["symbol"],
            "side": o["side"],
            "orderType": o["order_type"],
            "price": float(o["price"]),
            "qty": int(o["qty"]),
            "filledPrice": float(o["filled_price"]) if o["filled_price"] is not None else None,
            "filledQty": int(o["filled_qty"]),
            "fee": float(o["fee"]),
            "tax": float(o["tax"]),
            "status": o["status"],
            "source": o["source"],
            "note": o["note"] or "",
        }
        for o in ord_rows
    ]

    return {
        "account": {
            "initialCash": round(initial_cash, 0),
            "cash": round(cash, 0),
            "holdingsValue": round(holdings_value, 0),
            "nav": round(nav, 0),
            "unrealizedPnl": round(unrealized_pnl, 0),
            "realizedPnl": round(float(acc["realized_pnl"]), 0),
            "totalFees": round(float(acc["total_fees"]), 0),
            "totalPnl": round(total_pnl, 0),
            "totalPnlPct": round(total_pnl_pct, 2),
            "updatedAt": acc["updated_at"],
        },
        "positions": positions,
        "openOrders": [o for o in orders if o["status"] == "PENDING"],
        "orders": orders,
        "autoConfig": {
            "enabled": bool(cfg_row["enabled"]),
            "maxPosPct": float(cfg_row["max_pos_pct"]),
            "maxPositions": int(cfg_row["max_positions"]),
            "stopLossPct": float(cfg_row["stop_loss_pct"]),
            "takeProfitPct": float(cfg_row["take_profit_pct"]),
            "strategyMode": cfg_row["strategy_mode"],
            "marketGuard": bool(cfg_row["market_guard"]),
            "enforceT25": bool(cfg_row["enforce_t25"]),
            "watchlistCsv": cfg_row["watchlist_csv"],
            "intervalMinutes": int(cfg_row["interval_minutes"]),
            "lastRunAt": cfg_row["last_run_at"],
        },
        "autoRuntime": get_auto_trade_runtime(),
        "autoLogs": [
            {
                "id": int(l["id"]),
                "createdAt": l["created_at"],
                "symbol": l["symbol"],
                "action": l["action"],
                "reason": l["reason"],
                "orderId": l["order_id"],
            }
            for l in log_rows
        ],
    }


def _append_auto_log(symbol: str, action: str, reason: str, order_id: Optional[int], db_path: Path | str) -> None:
    with _PT_LOCK:
        with _connect(db_path) as conn:
            conn.execute(
                "INSERT INTO pt_auto_logs (created_at, symbol, action, reason, order_id) VALUES (?, ?, ?, ?, ?)",
                (_now_str(), symbol, action, reason, order_id),
            )
            conn.execute(
                "DELETE FROM pt_auto_logs WHERE id NOT IN (SELECT id FROM pt_auto_logs ORDER BY id DESC LIMIT 120)"
            )
            conn.commit()


def match_pending_orders(
    live_quotes: dict[str, dict[str, Any]],
    *,
    db_path: Path | str = DEFAULT_PT_DB,
) -> list[dict[str, Any]]:
    """Fill PENDING limit orders when live market price crosses the limit price."""
    init_paper_db(db_path)
    if not live_quotes:
        return []
    today = _today_str()
    avail_dt = (pd.Timestamp(today) + BDay(2)).strftime("%Y-%m-%d")
    filled_actions: list[dict[str, Any]] = []

    with _PT_LOCK:
        with _connect(db_path) as conn:
            pending_rows = conn.execute(
                "SELECT * FROM pt_orders WHERE status = 'PENDING' ORDER BY id ASC"
            ).fetchall()
            if not pending_rows:
                return []
            cfg = conn.execute("SELECT enforce_t25 FROM pt_auto_config WHERE id = 1").fetchone()
            enforce_t25 = bool(cfg["enforce_t25"]) if cfg else True

            for ord_row in pending_rows:
                oid = int(ord_row["id"])
                sym = str(ord_row["symbol"]).upper()
                side = str(ord_row["side"]).upper()
                limit_px = float(ord_row["price"])
                qty = int(ord_row["qty"])
                q = live_quotes.get(sym)
                if not q:
                    continue
                match_vnd = float(q["matchVnd"])

                if side == "BUY" and match_vnd <= limit_px + 1e-6:
                    res_upd = conn.execute(
                        "UPDATE pt_orders SET status = 'FILLED', filled_price = ?, filled_qty = ?, fee = ? WHERE id = ? AND status = 'PENDING'",
                        (match_vnd, qty, round(match_vnd * qty * FEE_BUY_RATE, 0), oid),
                    )
                    if res_upd.rowcount != 1:
                        continue
                    fee = round(match_vnd * qty * FEE_BUY_RATE, 0)
                    actual_cost = match_vnd * qty + fee
                    reserved_cost = limit_px * qty * (1.0 + FEE_BUY_RATE)
                    refund = max(0.0, reserved_cost - actual_cost)

                    acc = conn.execute("SELECT cash, total_fees FROM pt_account WHERE id = 1").fetchone()
                    conn.execute(
                        "UPDATE pt_account SET cash = ?, total_fees = ?, updated_at = ? WHERE id = 1",
                        (float(acc["cash"]) + refund, float(acc["total_fees"]) + fee, _now_str()),
                    )
                    pos = conn.execute("SELECT * FROM pt_positions WHERE symbol = ?", (sym,)).fetchone()
                    if pos:
                        old_qty = int(pos["total_qty"])
                        old_cost = float(pos["avg_cost"])
                        new_qty = old_qty + qty
                        new_avg = ((old_qty * old_cost) + actual_cost) / new_qty
                        conn.execute(
                            "UPDATE pt_positions SET total_qty = ?, avg_cost = ?, updated_at = ? WHERE symbol = ?",
                            (new_qty, new_avg, _now_str(), sym),
                        )
                    else:
                        conn.execute(
                            "INSERT INTO pt_positions (symbol, total_qty, avg_cost, updated_at) VALUES (?, ?, ?, ?)",
                            (sym, qty, actual_cost / qty, _now_str()),
                        )
                    conn.execute(
                        "INSERT INTO pt_lots (symbol, buy_date, available_date, qty_remaining, buy_price) VALUES (?, ?, ?, ?, ?)",
                        (sym, today, avail_dt, qty, match_vnd),
                    )
                    reason = f"Khớp lệnh chờ MUA {qty:,} {sym} @ {match_vnd:,.0f}đ"
                    conn.execute(
                        "INSERT INTO pt_auto_logs (created_at, symbol, action, reason, order_id) VALUES (?, ?, 'FILL_PENDING', ?, ?)",
                        (_now_str(), sym, reason, oid),
                    )
                    filled_actions.append({"symbol": sym, "action": "FILL_PENDING", "side": "BUY", "qty": qty, "reason": reason})

                elif side == "SELL" and match_vnd >= limit_px - 1e-6:
                    pos = conn.execute("SELECT * FROM pt_positions WHERE symbol = ?", (sym,)).fetchone()
                    if not pos or int(pos["total_qty"]) < qty:
                        continue
                    lots = conn.execute(
                        "SELECT * FROM pt_lots WHERE symbol = ? AND qty_remaining > 0 ORDER BY id ASC",
                        (sym,),
                    ).fetchall()
                    sellable = sum(int(l["qty_remaining"]) for l in lots if str(l["available_date"]) <= today) if enforce_t25 else int(pos["total_qty"])
                    if sellable < qty:
                        continue

                    gross = match_vnd * qty
                    fee = round(gross * FEE_SELL_RATE, 0)
                    tax = round(gross * TAX_SELL_RATE, 0)
                    res_upd = conn.execute(
                        "UPDATE pt_orders SET status = 'FILLED', filled_price = ?, filled_qty = ?, fee = ?, tax = ? WHERE id = ? AND status = 'PENDING'",
                        (match_vnd, qty, fee, tax, oid),
                    )
                    if res_upd.rowcount != 1:
                        continue

                    net_proceeds = gross - fee - tax
                    avg_cost = float(pos["avg_cost"])
                    pnl = net_proceeds - (avg_cost * qty)

                    rem = qty
                    for lot in lots:
                        if rem <= 0:
                            break
                        if enforce_t25 and str(lot["available_date"]) > today:
                            continue
                        lot_q = int(lot["qty_remaining"])
                        take = min(rem, lot_q)
                        conn.execute(
                            "UPDATE pt_lots SET qty_remaining = ? WHERE id = ?",
                            (lot_q - take, int(lot["id"])),
                        )
                        rem -= take

                    new_qty = int(pos["total_qty"]) - qty
                    if new_qty <= 0:
                        conn.execute("DELETE FROM pt_positions WHERE symbol = ?", (sym,))
                    else:
                        conn.execute(
                            "UPDATE pt_positions SET total_qty = ?, updated_at = ? WHERE symbol = ?",
                            (new_qty, _now_str(), sym),
                        )

                    acc = conn.execute("SELECT cash, realized_pnl, total_fees FROM pt_account WHERE id = 1").fetchone()
                    conn.execute(
                        "UPDATE pt_account SET cash = ?, realized_pnl = ?, total_fees = ?, updated_at = ? WHERE id = 1",
                        (float(acc["cash"]) + net_proceeds, float(acc["realized_pnl"]) + pnl, float(acc["total_fees"]) + fee + tax, _now_str()),
                    )
                    reason = f"Khớp lệnh chờ BÁN {qty:,} {sym} @ {match_vnd:,.0f}đ"
                    conn.execute(
                        "INSERT INTO pt_auto_logs (created_at, symbol, action, reason, order_id) VALUES (?, ?, 'FILL_PENDING', ?, ?)",
                        (_now_str(), sym, reason, oid),
                    )
                    filled_actions.append({"symbol": sym, "action": "FILL_PENDING", "side": "SELL", "qty": qty, "reason": reason})

            conn.commit()
    return filled_actions


def run_auto_trade_cycle(
    cache_dir: Path | str = BASE_DIR / "data_cache",
    *,
    db_path: Path | str = DEFAULT_PT_DB,
    quote_map_override: Optional[dict[str, dict[str, Any]]] = None,
    ohlcv_loader_override: Optional[Any] = None,
) -> dict[str, Any]:
    """Run one deterministic Auto-Trade cycle (Pending match, Exits/SL/TP, Market Guard + Entries)."""
    with _AUTO_CYCLE_LOCK:
        _set_auto_runtime(cycleInProgress=True, lastHeartbeatAt=_now_str())
        try:
            state = get_paper_portfolio_state(live_quotes=quote_map_override, db_path=db_path)
            cfg = state["autoConfig"]
            watchlist = [s.strip().upper() for s in str(cfg["watchlistCsv"]).split(",") if s.strip()]
            held_syms = [p["symbol"] for p in state["positions"]]
            pending_syms = [o["symbol"] for o in state.get("openOrders", [])]
            all_syms = sorted(set(held_syms) | set(watchlist) | set(pending_syms))

            quotes = dict(quote_map_override or {})
            if not quotes and all_syms:
                board = fetch_vndirect_board(basket="CUSTOM", custom_symbols=all_syms, db_path=db_path, force_refresh=True)
                for r in board.get("rows") or []:
                    quotes[r["symbol"]] = r

            def _load(sym: str) -> pd.DataFrame:
                if ohlcv_loader_override is not None:
                    return ohlcv_loader_override(sym)
                return load_latest_ohlcv(sym, cache_dir=cache_dir, force_refresh=False)

            actions: list[dict[str, Any]] = match_pending_orders(quotes, db_path=db_path)
            if actions:
                state = get_paper_portfolio_state(live_quotes=quotes, db_path=db_path)

            sl_pct = float(cfg["stopLossPct"])
            tp_pct = float(cfg["takeProfitPct"])

            # Step A: Check Exits (SL, TP, Best Indicator BÁN, Reversal Bear Convergence)
            for pos in state["positions"]:
                sym = pos["symbol"]
                sellable = int(pos["sellableQty"])
                if sellable < 100:
                    continue
                q = quotes.get(sym)
                if not q:
                    continue
                cur_px = float(q["matchVnd"])
                avg_cost = float(pos["avgCost"])
                pnl_pct = ((cur_px / avg_cost) - 1.0) * 100.0 if avg_cost > 0 else 0.0

                sell_reason = None
                if pnl_pct <= -sl_pct:
                    sell_reason = f"Cắt lỗ tự động ({pnl_pct:+.2f}% <= -{sl_pct:.1f}%)"
                elif pnl_pct >= tp_pct:
                    sell_reason = f"Chốt lời tự động ({pnl_pct:+.2f}% >= +{tp_pct:.1f}%)"
                else:
                    try:
                        df = _load(sym)
                        bi = optimize_best_indicator_for_stock(df, symbol=sym)
                        best = (bi or {}).get("best") or {}
                        if best.get("currentSignal") == "BÁN / THOÁT":
                            sell_reason = f"Chỉ số tối ưu {best.get('name')} phát tín hiệu BÁN / THOÁT"
                        elif pnl_pct > 0:
                            rev = evaluate_reversal_convergence(df, is_index=False)
                            if int(rev.get("bearCount", 0)) >= 5:
                                sell_reason = f"Hội tụ {rev['bearCount']}/7 tín hiệu đảo chiều giảm — bảo toàn lợi nhuận"
                    except Exception:
                        pass

                if sell_reason:
                    try:
                        res = place_paper_order(
                            sym, "SELL", "MP", cur_px, sellable,
                            live_quote=q, source="AUTO_BOT", note=sell_reason, db_path=db_path,
                        )
                        _append_auto_log(sym, "SELL", sell_reason, res["orderId"], db_path)
                        actions.append({"symbol": sym, "action": "SELL", "reason": sell_reason, "qty": sellable})
                    except Exception as exc:
                        _append_auto_log(sym, "SELL_SKIP", f"Không thể bán {sym}: {exc}", None, db_path)

            # Refresh state after exits
            state = get_paper_portfolio_state(live_quotes=quotes, db_path=db_path)
            held_set = {p["symbol"] for p in state["positions"]}

            # Step B: Check Market Guard & Entries
            try:
                vni_df = _load("VNINDEX")
                regime = evaluate_market_regime(vni_df)
            except Exception:
                vni_df = pd.DataFrame()
                regime = {"code": "sideways", "label": "Giằng co"}

            if cfg["marketGuard"] and regime.get("code") == "downtrend":
                msg = f"Market Guard khóa mua mới: {regime.get('label', 'VN-Index suy giảm')}."
                _append_auto_log("VNINDEX", "HOLD_CASH", msg, None, db_path)
                actions.append({"symbol": "VNINDEX", "action": "HOLD_CASH", "reason": msg})
            elif len(held_set) < int(cfg["maxPositions"]):
                nav = float(state["account"]["nav"])
                cash = float(state["account"]["cash"])
                max_alloc = nav * (float(cfg["maxPosPct"]) / 100.0)

                for sym in watchlist:
                    if len(held_set) >= int(cfg["maxPositions"]):
                        break
                    if sym in held_set:
                        continue
                    q = quotes.get(sym)
                    if not q:
                        continue
                    try:
                        df = _load(sym)
                        st = analyze_stock_structure(sym, df, vnindex_df=vni_df if not vni_df.empty else None)
                        bi = optimize_best_indicator_for_stock(df, symbol=sym)
                        best = (bi or {}).get("best") or {}
                        sig = best.get("currentSignal", "")
                        if st["minerviniPassed"] >= 5 and sig in {"MUA MỚI", "ĐANG GIỮ"}:
                            if cfg["strategyMode"] == "consensus_ai":
                                ad = forecast_adaptive_stock(df, vnindex_df=vni_df if not vni_df.empty else None, pred_len=15)
                                if not ad.get("available") or float(ad.get("expectedPctFinal") or 0.0) < 1.0:
                                    continue
                            px_vnd = float(q["matchVnd"])
                            budget = min(cash, max_alloc)
                            lots = int(budget // (100.0 * px_vnd * (1.0 + FEE_BUY_RATE)))
                            if lots >= 1:
                                qty = lots * 100
                                reason = (
                                    f"Minervini {st['minerviniPassed']}/8 + {best.get('name')} ({sig}, LN 3N {best.get('totalReturnPct', 0):+.1f}%)"
                                )
                                res = place_paper_order(
                                    sym, "BUY", "MP", px_vnd, qty,
                                    live_quote=q, source="AUTO_BOT", note=reason, db_path=db_path,
                                )
                                _append_auto_log(sym, "BUY", reason, res["orderId"], db_path)
                                actions.append({"symbol": sym, "action": "BUY", "reason": reason, "qty": qty})
                                held_set.add(sym)
                                cash -= qty * px_vnd * (1.0 + FEE_BUY_RATE)
                    except Exception:
                        continue

            if not actions:
                scan_msg = f"Đã quét {len(watchlist)} mã (VN-Index: {regime.get('label', 'Giằng co')}) — Chưa có điểm vào/thoát mới."
                _append_auto_log("MARKET", "SCAN", scan_msg, None, db_path)
                summary_txt = scan_msg
            else:
                summary_txt = f"{len(actions)} hành động: " + "; ".join(f"{a['action']} {a['symbol']}" for a in actions[:3])

            ran_at = _now_str()
            with _PT_LOCK:
                with _connect(db_path) as conn:
                    conn.execute("UPDATE pt_auto_config SET last_run_at = ? WHERE id = 1", (ran_at,))
                    conn.commit()

            with _AUTO_RUNTIME_LOCK:
                _AUTO_RUNTIME["cyclesCompleted"] = int(_AUTO_RUNTIME.get("cyclesCompleted", 0)) + 1
                _AUTO_RUNTIME["lastCycleAt"] = ran_at
                _AUTO_RUNTIME["lastHeartbeatAt"] = ran_at
                _AUTO_RUNTIME["lastDecisionSummary"] = summary_txt
                _AUTO_RUNTIME["lastError"] = None

            return {
                "ranAt": ran_at,
                "actionsCount": len(actions),
                "actions": actions,
                "state": get_paper_portfolio_state(live_quotes=quotes, db_path=db_path),
            }
        finally:
            _set_auto_runtime(cycleInProgress=False)


def start_auto_trade_daemon(
    cache_dir: Path | str = BASE_DIR / "data_cache",
    *,
    db_path: Path | str = DEFAULT_PT_DB,
    interval_override_sec: Optional[float] = None,
    quote_map_override: Optional[dict[str, dict[str, Any]]] = None,
    ohlcv_loader_override: Optional[Any] = None,
) -> dict[str, Any]:
    """Start persistent background worker that runs Auto-Trade continuously whenever enabled=1."""
    global _AUTO_THREAD
    init_paper_db(db_path)
    if _AUTO_THREAD is not None and _AUTO_THREAD.is_alive():
        return get_auto_trade_runtime()

    _AUTO_STOP_EVENT.clear()
    _AUTO_WAKE_EVENT.clear()
    _set_auto_runtime(
        workerRunning=True,
        cyclesCompleted=0,
        lastCycleAt=None,
        nextCycleAt=None,
        lastDecisionSummary=None,
        lastError=None,
        lastHeartbeatAt=_now_str(),
    )

    def _loop() -> None:
        while not _AUTO_STOP_EVENT.is_set():
            try:
                with _PT_LOCK:
                    with _connect(db_path) as conn:
                        cfg = conn.execute("SELECT enabled, interval_minutes FROM pt_auto_config WHERE id = 1").fetchone()
                enabled = bool(cfg["enabled"]) if cfg else False
                interval_min = max(1, min(60, int(cfg["interval_minutes"]))) if cfg else 5
                _set_auto_runtime(lastHeartbeatAt=_now_str())

                if not enabled:
                    _set_auto_runtime(nextCycleAt=None)
                    _AUTO_WAKE_EVENT.wait(timeout=3.0)
                    _AUTO_WAKE_EVENT.clear()
                    continue

                run_auto_trade_cycle(
                    cache_dir,
                    db_path=db_path,
                    quote_map_override=quote_map_override,
                    ohlcv_loader_override=ohlcv_loader_override,
                )
                wait_sec = float(interval_override_sec) if interval_override_sec is not None else max(30.0, float(interval_min) * 60.0)
                next_ts = (pd.Timestamp.now(tz=VN_TZ) + pd.Timedelta(seconds=wait_sec)).strftime("%Y-%m-%d %H:%M:%S")
                _set_auto_runtime(nextCycleAt=next_ts)
                _AUTO_WAKE_EVENT.wait(timeout=wait_sec)
                _AUTO_WAKE_EVENT.clear()
            except Exception as exc:
                err_txt = str(exc)
                _set_auto_runtime(lastError=err_txt, lastHeartbeatAt=_now_str())
                try:
                    _append_auto_log("BOT", "ERROR", f"Lỗi chu kỳ Auto-Trade: {err_txt}", None, db_path)
                except Exception:
                    pass
                _AUTO_WAKE_EVENT.wait(timeout=10.0)
                _AUTO_WAKE_EVENT.clear()

        _set_auto_runtime(workerRunning=False, nextCycleAt=None)

    _AUTO_THREAD = threading.Thread(target=_loop, name="vnquant-auto-trade-daemon", daemon=True)
    _AUTO_THREAD.start()
    return get_auto_trade_runtime()


def stop_auto_trade_daemon(timeout: float = 3.0) -> None:
    global _AUTO_THREAD
    _AUTO_STOP_EVENT.set()
    _AUTO_WAKE_EVENT.set()
    if _AUTO_THREAD is not None and _AUTO_THREAD.is_alive():
        _AUTO_THREAD.join(timeout=timeout)
    _AUTO_THREAD = None
    _set_auto_runtime(workerRunning=False, cycleInProgress=False, nextCycleAt=None)
