from __future__ import annotations

import argparse
from pathlib import Path

from src.engine import BacktestConfig
from src.recommender import recommend_top_stocks
from src.scanner import scan_watchlist
from src.strategies import get_strategy
from src.telegram_notifier import (
    TelegramError,
    format_recommendations_message,
    format_scanner_message,
    get_telegram_credentials,
    send_telegram_message,
)


def main() -> int:
    parser = argparse.ArgumentParser(description="Send VNQuant stock alerts via Telegram Bot.")
    parser.add_argument(
        "--mode",
        choices=["all", "recommendations", "scanner"],
        default="all",
        help="What alert sections to send (default: all).",
    )
    parser.add_argument(
        "--horizon",
        choices=["short", "medium", "long", "all"],
        default="all",
        help="Recommendation horizons to compute (default: all).",
    )
    parser.add_argument(
        "--strategy",
        default="macd_trend",
        help="Strategy key for Watchlist scanner (default: macd_trend).",
    )
    parser.add_argument(
        "--capital",
        type=float,
        default=100_000_000.0,
        help="Initial NAV capital in VND (default: 100000000).",
    )
    parser.add_argument(
        "--alloc",
        type=float,
        default=50_000_000.0,
        help="Allocation per Watchlist trade in VND (default: 50000000).",
    )
    parser.add_argument(
        "--app-url",
        default="https://vnquant-hose.onrender.com",
        help="Public app URL included at bottom of Telegram alert.",
    )
    parser.add_argument(
        "--no-refresh",
        action="store_true",
        help="Use cached Parquet files instead of forcing VNDirect API refresh.",
    )
    parser.add_argument(
        "--skip-if-unconfigured",
        action="store_true",
        help="Exit 0 with notice if TELEGRAM_BOT_TOKEN or TELEGRAM_CHAT_ID is missing.",
    )
    args = parser.parse_args()

    token, cid = get_telegram_credentials()
    if not token or not cid:
        msg = (
            "TELEGRAM_BOT_TOKEN hoặc TELEGRAM_CHAT_ID chưa được cấu hình. "
            "Hãy tạo .env (xem .env.example) hoặc thêm GitHub Repository Secrets."
        )
        print(msg)
        return 0 if args.skip_if_unconfigured else 1

    base_dir = Path(__file__).resolve().parent
    watchlist_path = base_dir / "watchlist.txt"
    cache_dir = base_dir / "data_cache"
    force_refresh = not args.no_refresh

    cfg = BacktestConfig(initial_capital=args.capital)
    messages: list[str] = []

    if args.mode in {"recommendations", "all"}:
        horizons = ["short", "medium", "long"] if args.horizon == "all" else [args.horizon]
        payloads = []
        for idx, h in enumerate(horizons):
            payload = recommend_top_stocks(
                horizon=h,
                top_k=5,
                config=cfg,
                watchlist_path=watchlist_path,
                cache_dir=cache_dir,
                # Refresh VNDirect once on first horizon, then reuse fresh cache
                force_refresh=(force_refresh and idx == 0),
            )
            payloads.append(payload)
        messages.append(format_recommendations_message(payloads, app_url=args.app_url))

    if args.mode in {"scanner", "all"}:
        strat = get_strategy(args.strategy)
        rows = scan_watchlist(
            strategy_key=args.strategy,
            alloc_capital=args.alloc,
            capital=args.capital,
            watchlist_path=watchlist_path,
            cache_dir=cache_dir,
            force_refresh=(force_refresh and args.mode == "scanner"),
            resolution="D",
        )
        messages.append(
            format_scanner_message(
                rows=rows,
                strategy_name=strat.name,
                resolution="D",
                app_url=args.app_url,
            )
        )

    total_sent = 0
    try:
        for body in messages:
            res = send_telegram_message(body, bot_token=token, chat_id=cid)
            total_sent += int(res.get("messagesSent", 1))
    except TelegramError as exc:
        print(f"LỖI GỬI TELEGRAM: {exc}")
        return 1

    print(f"Đã gửi thành công {total_sent} tin nhắn Telegram tới Chat ID {cid}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
