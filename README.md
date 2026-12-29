# VNQuant AI — Cổ Phiếu Tăng Trưởng & Dự Báo Kronos OHLCV

Ứng dụng phân tích định lượng chứng khoán Việt Nam (HOSE / VN100) tập trung vào **2 tính năng cốt lõi**:
1. **Đề xuất Cổ phiếu Tăng trưởng Xuất sắc:** Sàng lọc rổ VN100 theo **Mark Minervini Stage-2 Trend Template + VCP (Volatility Contraction Pattern) + Cạn cung + RS Rating**, sau đó chấm điểm song song bằng mô hình nền tảng nến tài chính **`shiyu-coder/Kronos`** (`NeoQuasar/Kronos-small` / `Kronos-mini`).
2. **Phân tích Chuyên sâu 1 Cổ phiếu:** Kết hợp bảng kiểm 8 tiêu chí Minervini, cấu trúc Giá & Khối lượng, kế hoạch **Vùng mua / Cắt lỗ / Mục tiêu / R:R**, và mô phỏng **Kronos Monte Carlo** tạo dải xác suất P10–P90 cùng xác suất chạm Mục tiêu trước Cắt lỗ.

## Cài đặt & Khởi chạy

```powershell
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe -m uvicorn server:app --host 0.0.0.0 --port 8000
```

Mở trình duyệt tại `http://127.0.0.1:8000`.

## Kiểm thử

```powershell
.venv\Scripts\python.exe -m pytest -v
```
