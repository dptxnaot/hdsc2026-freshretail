# Dữ liệu

Không đưa các file dữ liệu lên GitHub (dung lượng lớn). Tải về từ nguồn gốc:

- Hugging Face: https://huggingface.co/datasets/Dingdong-Inc/FreshRetailNet-50K (giấy phép CC BY 4.0)
- Đặt `train.parquet` và `eval.parquet` vào thư mục này.

`FreshRetail_mau_3_cua_hang.csv` là file mẫu do đội tạo từ train: cửa hàng 0, 1, 2; 291 chuỗi × 90 ngày.
- Cột `ban_<h>h`: doanh số giờ h.
- Cột `het_<h>h`: 1 nếu giờ h hết hàng.

Đã kiểm tra: file mẫu khớp 100% với train.parquet.

| Cột | Ý nghĩa |
|---|---|
| hours_sale | doanh số 24 giờ (đã chuẩn hóa) |
| hours_stock_status | 24 giờ, **1 = hết hàng** |
| stock_hour6_22_cnt | số giờ hết hàng trong các giờ 6..21 |
| discount | giá bán / giá gốc (có khoảng 16 nghìn dòng = 0 và 34 dòng > 1, là giá trị bất thường) |
| holiday_flag | 1 cho **cuối tuần và ngày lễ** |
| activity_flag | có chương trình khuyến mãi |
| precpt, avg_temperature, avg_humidity, avg_wind_level | thời tiết theo cửa hàng và ngày |
