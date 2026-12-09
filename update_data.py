"""CLI tool to refresh daily OHLCV Parquet cache for all symbols in watchlist.txt."""
from __future__ import annotations

import argparse
from src.data_loader import get_latest_date_str, is_index_symbol, load_data, read_watchlist


def main() -> None:
    parser = argparse.ArgumentParser(description="Cập nhật dữ liệu chứng khoán VN từ VNDirect API.")
    parser.add_argument("--watchlist", default="watchlist.txt", help="Đường dẫn file watchlist.txt")
    parser.add_argument("--resolution", default="D", help="Khung thời gian (D, W, M, 60)")
    parser.add_argument("--cache-dir", default="data_cache", help="Thư mục lưu Parquet cache")
    args = parser.parse_args()

    symbols = read_watchlist(args.watchlist)
    print(f"Đang cập nhật {len(symbols)} mã từ VNDirect API (resolution={args.resolution})...")

    for sym in symbols:
        try:
            df = load_data(
                symbol=sym,
                resolution=args.resolution,
                force_refresh=True,
                cache_dir=args.cache_dir,
            )
            latest_date = get_latest_date_str(df)
            latest_close = df["close"].iloc[-1]
            unit = "điểm" if is_index_symbol(sym) else "VNĐ"
            print(f"  [OK] {sym:<8} | {len(df):>4} phiên | Mới nhất: {latest_date} | Đóng cửa: {latest_close:,.2f} {unit}")
        except Exception as exc:
            print(f"  [ERR] {sym:<8} | Lỗi: {exc}")


if __name__ == "__main__":
    main()
