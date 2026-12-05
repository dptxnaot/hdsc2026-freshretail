# Dự báo nhu cầu thực và đề xuất đặt hàng cho cửa hàng thực phẩm tươi sống

Đề tài dự thi **HUIT Data Science Challenge 2026**: *Dự báo nhu cầu có xét tình trạng hết hàng và tối ưu lượng nhập hàng tươi sống hằng ngày cho chuỗi bán lẻ*.

Web app: https://hdsc2026-freshretail.streamlit.app

**Bài toán:** khi hết hàng, doanh số ghi nhận được nhỏ hơn nhu cầu thật. Dự án gồm ba bước:
1. Khôi phục nhu cầu bị "che" trong các giờ hết hàng.
2. Dự báo nhu cầu ngày mai (cuốn chiếu).
3. Đề xuất lượng nhập hàng (newsvendor).

## Chạy nhanh toàn bộ quy trình

```powershell
pip install -r requirements.txt
```

```powershell
python run_all.py
```

`run_all.py` chạy lần lượt: nạp kho DuckDB → tiền xử lý → khôi phục nhu cầu → train và kiểm định → đẩy SQL Server → sinh dự án Power BI. Dừng ngay khi có lỗi và chỉ ra lệnh để chạy lại từ bước lỗi (`python run_all.py --tu 4`). Dùng `--nhanh` để bước train chỉ chạy trên 30 cửa hàng.

- Các file trong `src/frn/` là **thư viện**, không chạy trực tiếp.
- `pipeline/kho.py` và `scripts/common.py` là file dùng chung, chạy trực tiếp sẽ không làm gì.

## Cấu trúc

```
run_all.py                  chạy toàn bộ quy trình theo thứ tự
pipeline/                   p1_nap_kho → p2_tien_xu_ly → p3_khoi_phuc → p4_train_kiem_dinh → p5_day_sqlserver
powerbi/                    tao_pbip.py sinh dự án Power BI FreshRetail.pbip (đọc SQL Server FreshRetailDW)
warehouse/                  kho DuckDB freshretail.duckdb (tạo lại bằng run_all.py)
data/                       dữ liệu gốc (không đưa lên GitHub, xem data/README.md)
src/frn/                    thư viện của đội (KHÔNG chạy trực tiếp)
  io.py                     đọc parquet / file mẫu CSV → (meta, H, S)
  clean.py                  làm sạch discount, tách cuối tuần / ngày lễ
  metrics.py                WAPE, WPE, rho_DS
  recovery.py               BƯỚC 1: khôi phục theo hình dạng doanh số trong ngày + đánh giá giả lập (E1)
  forecast.py               BƯỚC 2: mô hình cơ sở + LightGBM nhiều ngày gốc (E2, E3)
  newsvendor.py             BƯỚC 3: lượng đặt tối ưu + mô phỏng chi phí (E6)
scripts/                    chạy thí nghiệm, ghi kết quả vào results/
notebooks/01_kham_pha_du_lieu.ipynb   khám phá dữ liệu, xuất hình vào results/figures/
app/app.py                  web app Streamlit cho quản lý cửa hàng
tests/                      kiểm tra các hàm lõi
results/                    kết quả thí nghiệm (json, parquet), hình báo cáo, dữ liệu gọn cho app (results/app/)
```

## Cài đặt và chạy

```powershell
pip install -r requirements.txt
```

```powershell
python -m pytest -q tests
```

```powershell
python scripts/run_recovery.py --source sample
```

```powershell
python scripts/run_forecast.py --source sample
```

```powershell
python scripts/run_newsvendor.py --source sample
```

```powershell
streamlit run app/app.py
```

- `--source sample`: file mẫu 3 cửa hàng. Chạy toàn bộ chuỗi lệnh khoảng 1–2 phút.
- `--source full`: toàn bộ 4,5 triệu dòng, cần khoảng 6–8 GB RAM. Với `run_forecast.py`, mặc định cách 3 ngày lấy một ngày gốc huấn luyện; tăng `--origin-step` hoặc chạy trên Kaggle/Colab nếu máy yếu.
- Các script so sánh thêm: `scripts/compare_recovery.py` (8 cách khôi phục), `scripts/compare_models.py` (5 mô hình học máy).

## Web app

Bản chạy trực tuyến: https://hdsc2026-freshretail.streamlit.app (Streamlit Community Cloud, file chính `app/app.py`, Python 3.12, thư viện trong `app/requirements.txt`).

App chỉ đọc dữ liệu gọn trong `results/app/` (khoảng 75 MB) cùng `results/p4_ket_qua_full.json` và `results/e1_compare_full_seed2026.json`, nên **không cần kho DuckDB hay dữ liệu gốc**. Sau khi chạy lại pipeline, `python app/chuan_bi_du_lieu.py` cập nhật `results/app/`.

## Thiết kế

- **Dự báo 1 ngày tới, cuốn chiếu**: mỗi tối dùng số liệu đến hết hôm đó để dự báo hôm sau; lag 1 hợp lệ.
- **Khôi phục nhu cầu bằng cách kết hợp** (`method="hybrid"` trong `src/frn/recovery.py`): tỷ trọng giờ (co về ngành cấp 3) kết hợp trung bình cùng thứ, trọng số là phần tỷ trọng giờ đã quan sát được.
- **Kiến trúc**: DuckDB/Parquet xử lý → Python (LightGBM, newsvendor) → SQL Server làm kho phục vụ → Power BI.

## Kết quả

**E1 – Khôi phục nhu cầu, TOÀN BỘ train** (888.756 ngày đủ hàng bị che giả lập, đánh giá tổng nhu cầu 6h–22h):

| Cách làm | WAPE | WPE |
|---|---|---|
| Giữ nguyên doanh số bị che | 37,8% | −37,8% |
| Tỷ trọng giờ theo chuỗi | 24,5% | +0,9% |
| **Kết hợp tỷ trọng giờ + trung bình cùng thứ** | **20,3%** | −2,7% |

Nhu cầu bị mất ước tính: **16,3%** (kết hợp) / 22,5% (tỷ trọng giờ). Chỉ số tách rời cung – cầu rho_DS: −0,29 (thô) → +0,21 (kết hợp) / +0,32 (tỷ trọng giờ).

**E2/E3 – Dự báo ngày mai, cuốn chiếu 7 ngày eval – TOÀN BỘ dữ liệu** (898 cửa hàng, 206.562 dòng đủ hàng, nhu cầu thật = doanh số quan sát):

| Phương pháp | WAPE | WPE |
|---|---|---|
| Trung bình 7 ngày gần nhất | 31,2% | −1,5% |
| Cùng thứ tuần trước | 38,9% | −0,8% |
| LightGBM (doanh số thô) | 29,6% | −7,6% |
| LightGBM (dữ liệu mức 1, bỏ biến hết hàng) | 30,2% | −7,7% |
| LightGBM (khôi phục theo tỷ trọng giờ) | 31,1% | +9,6% |
| **LightGBM (khôi phục kết hợp)** | **28,3%** | +2,6% |

KTC 95% (bootstrap theo cửa hàng, 1.000 lần) của chênh lệch WAPE: kết hợp − thô [−1,33; −1,08] điểm; kết hợp − TB 7 ngày [−3,02; −2,62]; kết hợp − mức 1 [−1,94; −1,66].
Độ phủ thực tế của P80: 83,2% (khôi phục kết hợp) so với 76,3% (dữ liệu thô).
Theo nhóm: khôi phục có lợi với hàng bán nhanh (25,0% → 22,3%) và hay hết hàng (26,3% → 24,1%); bất lợi với hàng bán chậm (39,4% → 40,9%) và nhu cầu thất thường (39,9% → 42,1%).

**E6 – Đặt hàng – TOÀN BỘ dữ liệu** (chi phí so với nhập bằng trung bình 7 ngày; chỉ tính ngày đủ hàng):

| Co:Cu | Newsvendor thô | Newsvendor mức 1 | **Newsvendor khôi phục** | Tỷ lệ đáp ứng (khôi phục) |
|---|---|---|---|---|
| 1:1 | 0,93 | 0,94 | **0,91** | 87% |
| 1:2 | 0,87 | 0,88 | **0,85** | 92% |
| 1:4 | 0,70 | 0,72 | **0,68** | 95% |

Cách nhập hiện tại (TB 7 ngày) đáp ứng 83,7% nhu cầu.

**Hình cho báo cáo:** `python scripts/ve_hinh_bao_cao.py` → 8 hình trong `results/figures/bao_cao/`.

## Hướng phát triển

- Chạy so sánh 5 mô hình học máy (E3b) trên toàn bộ dữ liệu; thêm mức dữ liệu 2 cho E7.
- Phân tích rho_DS dương: nhu cầu đột biến gây hết hàng hay khôi phục quá tay.

## Nguồn dữ liệu và ghi chú

- **Dữ liệu:** Wang, Y. et al. (2025). *FreshRetailNet-50K: A Stockout-Annotated Censored Demand Dataset for Latent Demand Recovery and Forecasting in Fresh Retail*. arXiv:2505.16319. Giấy phép CC BY 4.0.
- **Phần đội tự phát triển:** khôi phục nhu cầu theo hình dạng doanh số trong ngày, dự báo LightGBM nhiều ngày gốc, newsvendor, kho dữ liệu, dashboard và web app. Các mô hình học sâu (TimesNet, TFT…) thuộc bài báo gốc, không nằm trong repo này.
- `holiday_flag` gồm cả cuối tuần. Doanh số đã chuẩn hóa, nên chi phí chỉ là tương đối.
- E6 chỉ chấm trên ngày đủ hàng (nhu cầu thật quan sát được). Bản chấm trên mọi ngày, lấy nhu cầu khôi phục làm đáp án, nằm ở khóa `all_vs_recovered` trong `results/p4_ket_qua_full.json`; bản này dựa trên giả định nên chỉ dùng để tham khảo.
