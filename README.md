# VNQuant — Ứng dụng Backtest & Quét tín hiệu chứng khoán Việt Nam (HOSE / VN-Index)

Ứng dụng phân tích định lượng chạy cục bộ/remote bằng **Python (FastAPI)** kết hợp giao diện web sáng (**Tailwind CSS + Plotly.js**), sử dụng dữ liệu lịch sử điều chỉnh từ **VNDirect Chart API (`dchart-api`)** và hỗ trợ nạp file `.csv` offline.

## Tính năng chính
- **Tuân thủ 6 quy tắc thị trường Việt Nam (`src/engine.py`):**
  1. **Chỉ mua (Long-only):** Không bán khống trên thị trường cơ sở.
  2. **Khối lượng lô chẵn (Lô 100):** Làm tròn xuống bội số 100 cổ phiếu; bỏ qua nếu tiền mặt không đủ 1 lô.
  3. **Chu kỳ thanh toán T+2.5:** Cổ phiếu mua tại phiên `i` chỉ được bán từ phiên `i + 3` trở đi.
  4. **Zero Look-ahead Bias:** Tín hiệu tại `Close(t)` chỉ khớp tại `Open(t + 1)`.
  5. **Phí, Thuế & Trượt giá tùy chỉnh:** Mặc định phí mua `0.15%`, phí bán `0.15%`, thuế TNCN `0.10%`, trượt giá `0.00%`.
  6. **Kiểm tra trần / sàn HOSE (±7%):** Từ chối lệnh Mua nếu chạm trần (`Open == High`, tăng ≥ 6.8%); từ chối lệnh Bán và đẩy sang phiên kế tiếp nếu chạm sàn (`Open == Low`, giảm ≤ -6.8%).
- **6 chiến lược định lượng tích hợp (`src/strategies.py`):**
  - `SMA Crossover` (`fast=10`, `slow=30`)
  - `RSI Mean Reversion` (`period=14`, `oversold=30`, `overbought=70`)
  - `Donchian Breakout` (`entry=20`, `exit=10`)
  - `Trend Pullback (SMA + RSI)` (`trendPeriod=100`, `rsiPeriod=5`, `rsiBuy=30`, `exitMaPeriod=10`)
  - `Bollinger + RSI` (`bbPeriod=20`, `bbStd=2.0`, `rsiPeriod=14`, `rsiBuy=35`, `rsiSell=70`)
  - `MACD + Trend EMA` (`fast=12`, `slow=26`, `signal=9`, `trendPeriod=100`)
- **Dữ liệu & Cache Parquet (`src/data_loader.py`):** Tự động tải VNDirect API, quy đổi cổ phiếu sang **VNĐ** (`×1000`), giữ nguyên điểm cho chỉ số (`VNINDEX`, `VN30`, `HNXINDEX`, `UPCOM`), lưu cache `data_cache/{symbol}_{resolution}.parquet`.
- **Quét tín hiệu Watchlist (`src/scanner.py`):** Quét nhanh toàn bộ mã trong `watchlist.txt`, hiển thị tín hiệu phiên tới (`MUA` / `BÁN` / `GIỮ`), độ tin cậy quá khứ, cắt lỗ tham khảo `-7%` và khối lượng gợi ý theo lô `100`.
- **Mẫu hình Quá khứ & Dự phóng (`src/pattern_analog.py` + `POST /api/pattern-analog`):** Tìm Top mẫu hình tương đồng nhất trong lịch sử (cùng mùa vụ `±45 ngày` hoặc toàn bộ 10 năm) để tính xác suất tăng/giảm và dải dự phóng `P25–Median–P75`.
- **Phân tích & Tối ưu Chỉ số (`src/optimizer.py` + `POST /api/analysis`):** Tự động thử hơn 100 bộ tham số trên cả 6 chiến lược để tìm chỉ báo đạt lợi tức hoặc Sharpe cao nhất kèm kiểm chứng 30% dữ liệu cuối (OOS) và áp dụng 1-click sang Tab 1.

## Cài đặt môi trường

```powershell
python -m venv .venv
.venv\Scripts\pip.exe install -r requirements.txt
```

## Vận hành

### 1. Khởi chạy Web App (FastAPI + Giao diện)
```powershell
.venv\Scripts\python.exe -m uvicorn server:app --host 0.0.0.0 --port 8000
```
Mở trình duyệt hoặc Antigravity Web Preview tại: `http://localhost:8000`

### 2. Cập nhật dữ liệu cuối ngày cho toàn bộ `watchlist.txt`
```powershell
.venv\Scripts\python.exe update_data.py
```

### 3. Chạy kiểm thử tự động (`pytest`)
```powershell
.venv\Scripts\python.exe -m pytest -v
```

## Định dạng CSV đầu vào dự phòng
File `.csv` gồm 6 cột bắt buộc (giá cổ phiếu theo **VNĐ**, chỉ số theo **điểm**):
```csv
date,open,high,low,close,volume
2026-12-07,46500,47100,46200,46850,4120000
```

## Deploy miễn phí 24/7 lên Cloud (Render — Singapore)
Dự án đã cấu hình sẵn `render.yaml`, `Dockerfile` và endpoint `/health` để chạy 24/7 với đường link cố định dễ nhớ (ví dụ `https://vnquant-hose.onrender.com`), hoạt động ngay cả khi tắt máy tính:

1. **Đẩy code lên GitHub:** Tạo repo mới trên GitHub rồi push mã nguồn từ thư mục dự án:
   ```powershell
   git remote add origin https://github.com/<username>/<repo>.git
   git push -u origin main
   ```
2. **Deploy 1-click trên Render.com:** Đăng nhập [render.com](https://render.com) bằng GitHub → **New +** → **Blueprint** → chọn repo vừa đẩy. File `render.yaml` tự thiết lập máy chủ miễn phí tại **Singapore** (tên dịch vụ mặc định `vnquant-hose` → `https://vnquant-hose.onrender.com`, có thể đổi tên trước khi bấm Apply).
3. *(Tùy chọn)* **Giữ server luôn thức (Zero Cold-Start):** Tạo monitor miễn phí trên UptimeRobot trỏ tới `https://<ten-app>.onrender.com/health` mỗi 10 phút.

> *Lưu ý: Tín hiệu chỉ mang tính tham khảo kỹ thuật theo quy tắc định lượng, không phải khuyến nghị đầu tư.*
