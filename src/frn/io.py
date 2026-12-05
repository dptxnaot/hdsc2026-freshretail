"""Đọc dữ liệu FreshRetailNet-50K.

Mọi hàm đọc đều trả về bộ ba (meta, H, S):
- meta : DataFrame một dòng cho mỗi (cửa hàng, sản phẩm, ngày), đã sắp xếp theo
         store_id, product_id, dt; cột `series` là mã chuỗi 0..n_series-1.
- H    : mảng float (n_dong, 24), doanh số theo giờ.
- S    : mảng bool  (n_dong, 24), True = giờ đó HẾT HÀNG.

Thứ tự dòng của meta, H, S luôn khớp nhau.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

if __name__ == "__main__" and not __package__:  # bấm Run trực tiếp trong IDE: cho phép "from . import ..." hoạt động
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    __package__ = "frn"

from . import config

_LIST_COLS = ["hours_sale", "hours_stock_status"]


def _finish(meta: pd.DataFrame, H: np.ndarray, S: np.ndarray):
    meta = meta.copy()
    meta["dt"] = pd.to_datetime(meta["dt"])
    order = np.lexsort((meta["dt"].to_numpy(), meta["product_id"].to_numpy(), meta["store_id"].to_numpy()))
    meta = meta.iloc[order].reset_index(drop=True)
    H, S = H[order], S[order]
    meta["series"] = meta.groupby(config.SERIES_KEYS, sort=True).ngroup().astype(np.int32)
    return meta, H.astype(np.float64), S.astype(bool)


def load_parquet(path: Path | str, stores: list[int] | None = None):
    """Đọc file parquet gốc (train hoặc eval). `stores` để lọc một số cửa hàng."""
    filters = [("store_id", "in", list(stores))] if stores else None
    table = pq.read_table(path, filters=filters)
    H = table.column("hours_sale").combine_chunks().flatten().to_numpy(zero_copy_only=False).reshape(-1, 24)
    S = table.column("hours_stock_status").combine_chunks().flatten().to_numpy(zero_copy_only=False).reshape(-1, 24)
    meta = table.drop(_LIST_COLS).to_pandas()
    return _finish(meta, H, S)


def load_sample_csv(path: Path | str = config.SAMPLE_CSV):
    """Đọc file mẫu 3 cửa hàng của đội (cột ban_0h..ban_23h, het_0h..het_23h)."""
    df = pd.read_csv(path)
    ban = [f"ban_{h}h" for h in range(24)]
    het = [f"het_{h}h" for h in range(24)]
    H = df[ban].to_numpy(dtype=np.float64)
    S = df[het].to_numpy() == 1
    meta = df.drop(columns=ban + het)
    return _finish(meta, H, S)


def load_train(stores: list[int] | None = None):
    return load_parquet(config.TRAIN_PARQUET, stores)


def load_eval(stores: list[int] | None = None):
    return load_parquet(config.EVAL_PARQUET, stores)


def load(source: str = "sample"):
    """source = 'sample' (file mẫu 3 cửa hàng, chỉ có train) hoặc 'full' (train.parquet)."""
    if source == "sample":
        return load_sample_csv()
    if source == "full":
        return load_train()
    raise ValueError("source phải là 'sample' hoặc 'full'")


if __name__ == "__main__":  # bấm Run trực tiếp trong IDE → in hướng dẫn thay vì báo lỗi
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from frn import gioi_thieu

    gioi_thieu(__file__, __doc__)
