# SPEC — VNQuant Backtest & Quét tín hiệu chứng khoán Việt Nam (HOSE / VN-Index)

## 1. Quy tắc thị trường Việt Nam (Khóa cứng trong `src/engine.py`)
1. **Chỉ mua (Long-only):** Không hỗ trợ bán khống trên thị trường cổ phiếu cơ sở. Lệnh bán khi không nắm giữ cổ phiếu bị bỏ qua.
2. **Khối lượng lô chẵn (Lô 100):** Số cổ phiếu mỗi lệnh mua làm tròn xuống bội số `100`. Nếu tiền mặt khả dụng không đủ mua tối thiểu `100` cổ phiếu (bao gồm phí mua), lệnh bị bỏ qua.
3. **Chu kỳ thanh toán T+2.5 (khung Daily):** Cổ phiếu khớp mua tại phiên giao dịch thứ `i` chỉ đủ điều kiện bán từ phiên giao dịch thứ `i + 3` trở đi (đếm theo ngày giao dịch thực tế trong dữ liệu). Nếu có tín hiệu bán sớm hơn, lệnh bán được giữ trạng thái chờ tới phiên `i + 3`.
4. **Chống thiên lệch nhìn trước (Zero Look-ahead Bias):** Tín hiệu kỹ thuật tính trên giá **Close** phiên `t` chỉ được khớp lệnh ở giá **Open** phiên `t + 1`.
5. **Chi phí & Thuế (tùy chỉnh qua API/UI):**
   - Phí mua mặc định: `0.15%`
   - Phí bán mặc định: `0.15%`
   - Thuế TNCN khi bán: `0.10%`
   - Trượt giá mặc định: `0.00%`
6. **Kiểm tra trần / sàn (Biên độ HOSE ±7%):**
   - Tại phiên khớp `t + 1` so với `Close(t)`:
   - **Trắng bên bán (Chạm trần):** `Open(t+1) >= High(t+1)` và `(Open(t+1) - Close(t)) / Close(t) >= +6.8%` → Từ chối lệnh Mua.
   - **Trắng bên mua (Chạm sàn):** `Open(t+1) <= Low(t+1)` và `(Open(t+1) - Close(t)) / Close(t) <= -6.8%` → Từ chối lệnh Bán tại phiên `t + 1` và giữ nguyên trạng thái chờ để thử khớp lại ở phiên kế tiếp.

## 2. Đặc tả dữ liệu VNDirect API (`src/data_loader.py`)
- **Endpoint:** `GET https://dchart-api.vndirect.com.vn/dchart/history`
- **Tham số:** `resolution` (`D`, `W`, `M`, `60`), `symbol`, `from` (Unix timestamp giây), `to` (Unix timestamp giây).
- **Headers & Retry:** Gửi `User-Agent` trình duyệt chuẩn, `Accept: application/json`, `Referer: https://dchart.vndirect.com.vn/`, timeout `15s`, retry tối đa `3` lần.
- **Chuẩn hóa đơn vị & Múi giờ:**
  - Kiểm tra `payload["s"] == "ok"`.
  - Cổ phiếu nhân `1000` (từ nghìn đồng sang **VNĐ**). Các chỉ số (`VNINDEX`, `VN30`, `HNXINDEX`, `UPCOM`, `HNX30`) giữ nguyên đơn vị điểm.
  - Chuẩn hóa ngày theo múi giờ `Asia/Ho_Chi_Minh`, sắp xếp tăng dần, đúng 6 cột: `date`, `open`, `high`, `low`, `close`, `volume`.
- **Cache Parquet:** Lưu tại `data_cache/{symbol}_{resolution}.parquet`. Nút **Cập nhật dữ liệu mới nhất** tải lại toàn bộ chuỗi giá đã điều chỉnh và ghi đè cache. Hỗ trợ nạp CSV dự phòng 6 cột.

## 3. Chiến lược giao dịch (`src/strategies.py`)
- `SMACrossoverStrategy(fast_period=10, slow_period=30)`
- `RSIMeanReversionStrategy(period=14, oversold=30, overbought=70)`
- `DonchianBreakoutStrategy(entry_period=20, exit_period=10)`
- `TrendPullbackStrategy(trend_period=100, rsi_period=5, rsi_buy=30, exit_ma_period=10)`
- `BollingerRSIStrategy(bb_period=20, bb_std=2.0, rsi_period=14, rsi_buy=35, rsi_sell=70)`
- `MACDTrendStrategy(fast_period=12, slow_period=26, signal_period=9, trend_period=100)`

## 4. FastAPI Endpoints (`server.py`)
- `GET /`: Phục vụ giao diện `frontend/index.html`.
- `GET /api/watchlist`: Đọc danh sách mã trong `watchlist.txt`.
- `POST /api/backtest`: Chạy backtest theo cấu hình chiến lược, phí/thuế, khoảng ngày hoặc `csv_id`.
- `POST /api/scan`: Quét tín hiệu phiên tới và độ tin cậy lịch sử cho toàn bộ `watchlist.txt`.
- `POST /api/refresh`: Tải lại và ghi đè cache Parquet từ VNDirect API.
- `POST /api/upload-csv`: Kiểm tra và lưu tạm dữ liệu CSV offline để backtest.
- `POST /api/pattern-analog`: Tìm các mẫu hình tương đồng trong quá khứ (`seasonal` cùng mùa vụ hoặc `all` toàn bộ lịch sử) và tính dải xác suất dự phóng (`src/pattern_analog.py`).
- `POST /api/analysis`: Quét lưới tham số đa chiến lược tìm cấu hình đạt lợi tức / Sharpe / Profit Factor / Calmar cao nhất kèm kiểm chứng 30% OOS (`src/optimizer.py`).
