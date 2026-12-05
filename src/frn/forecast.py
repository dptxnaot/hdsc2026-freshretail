"""Bước 2 – Dự báo nhu cầu NGÀY MAI (1 ngày tới), cuốn chiếu.

Thiết kế "nhiều điểm gốc" (rolling origin):
- Tại mỗi ngày gốc T (tối hôm T, lúc đặt hàng), đặc trưng lịch sử chỉ dùng dữ liệu đến hết ngày T.
- Mục tiêu là nhu cầu ngày T+1 (horizon = 1). Hàm vẫn hỗ trợ horizon > 1 để so với bài báo gốc.
- Khi đánh giá trên 7 ngày eval: mỗi ngày dời gốc lên 1 ngày, dùng số liệu thật của hôm trước
  (giống cửa hàng cập nhật doanh số mỗi tối rồi đặt hàng cho hôm sau).
- Với horizon = 1, y_last chính là "nhu cầu hôm qua" (lag 1) và không gây rò rỉ.
- Biến của ngày mục tiêu (giảm giá, khuyến mãi, lịch, thời tiết) được coi là biết
  trước, giống giả định trong bài báo gốc (kế hoạch khuyến mãi + dự báo thời tiết).
Như vậy không có rò rỉ dữ liệu từ tương lai vào đặc trưng lịch sử.
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

FUTURE_COLS = ["discount_depth", "activity_flag", "is_weekend", "is_holiday",
               "precpt", "avg_temperature", "avg_humidity", "avg_wind_level"]
STATIC_COLS = ["city_id", "first_category_id", "second_category_id", "third_category_id"]
CATEGORICAL = ["city_id", "first_category_id", "second_category_id", "third_category_id", "dow"]


def to_matrix(daily: pd.DataFrame, col: str) -> tuple[np.ndarray, pd.DatetimeIndex]:
    """Chuyển cột theo ngày thành ma trận (n_series, n_days)."""
    pv = daily.pivot(index="series", columns="dt", values=col).sort_index(axis=1)
    return pv.to_numpy(dtype=float), pd.DatetimeIndex(pv.columns)


def last_k_mean(daily: pd.DataFrame, col: str, k: int = 7) -> pd.Series:
    """Mô hình cơ sở: trung bình k ngày gần nhất của mỗi chuỗi."""
    last = daily["dt"].max()
    sub = daily[daily["dt"] > last - pd.Timedelta(days=k)]
    return sub.groupby("series")[col].mean()


def weekday_mean(daily: pd.DataFrame, col: str, weeks: int = 4) -> pd.DataFrame:
    """Mô hình cơ sở theo mùa: trung bình cùng thứ trong `weeks` tuần gần nhất."""
    last = daily["dt"].max()
    sub = daily[daily["dt"] > last - pd.Timedelta(days=7 * weeks)]
    return sub.groupby(["series", sub["dt"].dt.dayofweek])[col].mean().unstack()


def _history_features(Y: np.ndarray, SR: np.ndarray, t: int) -> dict:
    """Đặc trưng lịch sử tính đến hết cột t (bao gồm t)."""
    def mean(a, k):
        return np.nanmean(a[:, max(0, t - k + 1): t + 1], axis=1)
    return {
        "y_last": Y[:, t],
        "y_mean7": mean(Y, 7),
        "y_mean14": mean(Y, 14),
        "y_mean28": mean(Y, 28),
        "y_std14": np.nanstd(Y[:, max(0, t - 13): t + 1], axis=1),
        "so_rate7": mean(SR, 7),
        "so_rate28": mean(SR, 28),
    }


def make_supervised(daily: pd.DataFrame, target: str, origins: list[pd.Timestamp], horizon: int = 7,
                    with_label: bool = True) -> pd.DataFrame:
    """Tạo bảng huấn luyện/dự báo.

    `daily` phải chứa đủ ngày cho cả lịch sử và các ngày mục tiêu
    (với dự báo eval: nối train + eval, nhãn eval chỉ dùng làm đáp án).
    Cần các cột: series, dt, target, stockout_ratio, FUTURE_COLS, STATIC_COLS.
    """
    Y, dates = to_matrix(daily, target)
    SR, _ = to_matrix(daily, "stockout_ratio")
    static = daily.drop_duplicates("series").set_index("series").sort_index()[STATIC_COLS]
    fut = {c: to_matrix(daily, c)[0] for c in FUTURE_COLS}
    pos = {d: i for i, d in enumerate(dates)}
    n_series = Y.shape[0]
    frames = []
    for o in origins:
        t = pos[pd.Timestamp(o)]
        hist = _history_features(Y, SR, t)
        # trung bình cùng thứ trong 4 tuần trước ngày gốc
        for h in range(1, horizon + 1):
            if t + h >= len(dates):
                break
            td = t + h
            same_dow = [td - 7 * w for w in range(1, 5) if td - 7 * w <= t]
            f = pd.DataFrame(hist)
            f["y_same_dow4"] = np.nanmean(Y[:, same_dow], axis=1) if same_dow else np.nan
            f["y_lag7"] = Y[:, td - 7] if 0 <= td - 7 <= t else np.nan  # cùng thứ tuần trước
            f["series"] = np.arange(n_series)
            f["origin"] = dates[t]
            f["dt"] = dates[td]
            f["h"] = h
            f["dow"] = dates[td].dayofweek
            for c in FUTURE_COLS:
                f[c] = fut[c][:, td]
            if with_label:
                f["y"] = Y[:, td]
            frames.append(f)
    out = pd.concat(frames, ignore_index=True)
    out = out.join(static, on="series")
    for c in CATEGORICAL:
        out[c] = out[c].astype("category")
    return out


def feature_cols(df: pd.DataFrame) -> list[str]:
    drop = {"series", "origin", "dt", "y"}
    return [c for c in df.columns if c not in drop]


def fit_lgbm(train_df: pd.DataFrame, objective: str = "tweedie", alpha: float | None = None,
             seed: int = 2026, num_boost_round: int = 400):
    """Huấn luyện LightGBM. objective='quantile' + alpha để dự báo phân vị."""
    import lightgbm as lgb
    params: dict[str, Any] = {"objective": objective, "learning_rate": 0.05, "num_leaves": 63,
              "min_data_in_leaf": 100, "feature_fraction": 0.8, "bagging_fraction": 0.8,
              "bagging_freq": 1, "seed": seed, "verbose": -1}
    if objective == "quantile":
        params["alpha"] = alpha
    X = train_df[feature_cols(train_df)]
    ds = lgb.Dataset(X, label=train_df["y"], categorical_feature=[c for c in CATEGORICAL if c in X.columns])
    return lgb.train(params, ds, num_boost_round=num_boost_round)


def predict(model, df: pd.DataFrame) -> np.ndarray:
    return np.clip(model.predict(df[feature_cols(df)]), 0, None)


if __name__ == "__main__":  # bấm Run trực tiếp trong IDE → in hướng dẫn thay vì báo lỗi
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from frn import gioi_thieu

    gioi_thieu(__file__, __doc__)
