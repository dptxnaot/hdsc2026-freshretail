"""Thư viện xử lý FreshRetailNet-50K cho đề tài HUIT Data Science Challenge 2026.

Các module:
- config     : đường dẫn, hằng số, seed
- io         : đọc dữ liệu parquet / file mẫu CSV thành (meta, H, S)
- clean      : làm sạch discount, tách cờ cuối tuần và ngày lễ
- metrics    : WAPE, WPE, chỉ số tách rời cung – cầu (rho_DS)
- recovery   : khôi phục nhu cầu bị che khi hết hàng + đánh giá bằng giả lập
- forecast   : mô hình cơ sở và LightGBM dự báo 7 ngày
- newsvendor : lượng đặt hàng tối ưu và mô phỏng chi phí
"""


def gioi_thieu(ten_file: str, doc: str | None) -> None:
    """In hướng dẫn khi một module thư viện bị bấm Run trực tiếp trong IDE (thay vì báo lỗi)."""
    import io
    import sys
    from pathlib import Path

    if isinstance(sys.stdout, io.TextIOWrapper):  # in được tiếng Việt cả khi output bị chuyển hướng
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    mo_ta = (doc or "").strip().splitlines()[0] if doc else ""
    print(f"[thư viện frn] {Path(ten_file).name}: {mo_ta}")
    print("File này chỉ chứa hàm để các bước khác gọi tới, chạy riêng không tạo ra kết quả gì.")
    print("  → Chạy toàn bộ quy trình : python run_all.py")
    print("  → Kiểm thử thư viện      : python -m pytest tests")


if __name__ == "__main__":
    gioi_thieu(__file__, __doc__)
