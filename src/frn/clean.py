"""Làm sạch và bổ sung biến cho bảng meta."""
from __future__ import annotations

import numpy as np
import pandas as pd

if __name__ == "__main__" and not __package__:  # bấm Run trực tiếp trong IDE: cho phép "from . import ..." hoạt động
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    __package__ = "frn"

from . import config


def add_calendar(meta: pd.DataFrame) -> pd.DataFrame:
    """Tách cờ cuối tuần khỏi `holiday_flag`.

    Trong dữ liệu gốc, holiday_flag = 1 cho cả thứ 7, chủ nhật và ngày lễ.
    Ở đây tạo:
    - is_weekend : thứ 7 / chủ nhật
    - is_holiday : ngày lễ rơi vào ngày thường (holiday_flag = 1 nhưng không phải cuối tuần)
    """
    out = meta.copy()
    out["dow"] = out["dt"].dt.dayofweek.astype(np.int8)
    out["is_weekend"] = (out["dow"] >= 5).astype(np.int8)
    out["is_holiday"] = ((out["holiday_flag"] == 1) & (out["is_weekend"] == 0)).astype(np.int8)
    return out


def clean_discount(meta: pd.DataFrame) -> pd.DataFrame:
    """discount là tỷ lệ giá bán / giá gốc.

    - discount = 0 (giá bằng 0) và discount > 1 là bất thường → đặt NaN và gắn cờ.
    - discount_depth = 1 - discount (mức giảm giá, 0 = không giảm).
    """
    out = meta.copy()
    bad = (out["discount"] <= 0) | (out["discount"] > 1)
    out["discount_bad"] = bad.astype(np.int8)
    out.loc[bad, "discount"] = np.nan
    out["discount_depth"] = 1.0 - out["discount"]
    return out


def add_stockout_summary(meta: pd.DataFrame, S: np.ndarray) -> pd.DataFrame:
    """Thêm số giờ hết hàng trong khung kinh doanh và giờ hết hàng đầu tiên."""
    out = meta.copy()
    Sb = S[:, config.BUSINESS_HOURS]
    out["so_hours"] = Sb.sum(1).astype(np.int8)
    first = np.where(Sb.any(1), Sb.argmax(1) + config.OPEN_HOUR, -1)
    out["first_so_hour"] = first.astype(np.int8)
    return out


def prepare(meta: pd.DataFrame, S: np.ndarray) -> pd.DataFrame:
    """Chạy toàn bộ bước làm sạch."""
    return add_stockout_summary(clean_discount(add_calendar(meta)), S)


if __name__ == "__main__":  # bấm Run trực tiếp trong IDE → in hướng dẫn thay vì báo lỗi
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from frn import gioi_thieu

    gioi_thieu(__file__, __doc__)
