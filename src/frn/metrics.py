"""Chỉ số đánh giá (theo bài báo FreshRetailNet-50K, mục 5.1)."""
from __future__ import annotations

import numpy as np
import pandas as pd


def wape(pred, true) -> float:
    """Weighted Absolute Percentage Error = sum|pred - true| / sum(true)."""
    pred, true = np.asarray(pred, float), np.asarray(true, float)
    return float(np.abs(pred - true).sum() / true.sum())


def wpe(pred, true) -> float:
    """Weighted Percentage Error = sum(pred - true) / sum(true). Âm = dự báo thấp."""
    pred, true = np.asarray(pred, float), np.asarray(true, float)
    return float((pred - true).sum() / true.sum())


def report(pred, true) -> dict:
    return {"WAPE": wape(pred, true), "WPE": wpe(pred, true), "n": int(len(true))}


def rho_ds(series, stockout_ratio, demand, weight=None) -> float:
    """Chỉ số tách rời cung – cầu (Decoupling Score).

    Với mỗi chuỗi i: tương quan Pearson theo thời gian giữa tỷ lệ hết hàng
    trong ngày và nhu cầu (đã khôi phục) của ngày đó; rồi lấy trung bình có
    trọng số theo doanh số trung bình của chuỗi. Gần 0 = nhu cầu khôi phục
    không còn bị hết hàng kéo xuống.
    """
    df = pd.DataFrame({"s": series, "sr": stockout_ratio, "d": demand})
    if weight is None:
        weight = demand
    df["w"] = weight
    g = df.groupby("s")
    corr = g.apply(lambda x: x["sr"].corr(x["d"]) if x["sr"].std() > 0 and x["d"].std() > 0 else np.nan,
                   include_groups=False)
    w = g["w"].mean()
    ok = corr.notna()
    return float((corr[ok] * w[ok]).sum() / w[ok].sum())


if __name__ == "__main__":  # bấm Run trực tiếp trong IDE → in hướng dẫn thay vì báo lỗi
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from frn import gioi_thieu

    gioi_thieu(__file__, __doc__)
