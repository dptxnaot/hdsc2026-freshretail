"""Đường dẫn và hằng số dùng chung."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"

TRAIN_PARQUET = DATA_DIR / "train.parquet"
EVAL_PARQUET = DATA_DIR / "eval.parquet"
SAMPLE_CSV = DATA_DIR / "FreshRetail_mau_3_cua_hang.csv"

# Khung giờ kinh doanh dùng cho phân tích hết hàng.
# stock_hour6_22_cnt trong dữ liệu gốc = số giờ hết hàng ở các giờ 6..21 (16 giờ).
OPEN_HOUR = 6
CLOSE_HOUR = 22  # không bao gồm
BUSINESS_HOURS = slice(OPEN_HOUR, CLOSE_HOUR)
N_BUSINESS_HOURS = CLOSE_HOUR - OPEN_HOUR

SERIES_KEYS = ["store_id", "product_id"]
SEED = 2026

# Mốc chia thời gian bên trong train (31 ngày cuối, 26/05–25/06, dùng để kiểm định)
TRAIN_VALID_SPLIT = "2024-05-26"


if __name__ == "__main__":  # bấm Run trực tiếp trong IDE → in hướng dẫn thay vì báo lỗi
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from frn import gioi_thieu

    gioi_thieu(__file__, __doc__)
