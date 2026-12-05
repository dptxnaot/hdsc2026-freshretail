"""Bước 1 – Khôi phục nhu cầu bị "che" khi hết hàng.

Hai phương pháp (chọn bằng tham số method):

1. "profile" – theo HÌNH DẠNG DOANH SỐ TRONG NGÀY.
   Từ các ngày KHÔNG hết hàng, tính tỷ trọng doanh số từng giờ kinh doanh (6h..21h)
   của mỗi chuỗi, gọi là p_h (tổng = 1). Ngày có hết hàng, với A là tập giờ còn hàng:
       nhu cầu cả ngày ≈ (doanh số các giờ còn hàng) / (tổng p_h trên A)

2. "hybrid" – KẾT HỢP (phương pháp chính của đội).
   Hai ước lượng cho cùng một ngày:
       (a) theo tỷ trọng giờ như trên (tỷ trọng được co về ngành cấp 3 khi chuỗi ít dữ liệu)
       (b) nhu cầu trung bình của các ngày đủ hàng CÙNG THỨ trong tuần
   Trọng số w = tổng tỷ trọng các giờ còn hàng (phần ngày đã quan sát được):
       nhu cầu cả ngày = max(doanh số quan sát, w·(a) + (1 − w)·(b))
   Hết hàng muộn (w lớn) → tin (a); hết hàng sớm (w nhỏ) → tin (b).

Cả hai đều giữ nguyên doanh số ở giờ còn hàng và chỉ điền giờ hết hàng, giống công thức
d = y ⊙ s + d̂ ⊙ (1 − s) của bài báo gốc. Phần nhu cầu còn thiếu được chia cho các giờ hết
hàng theo tỷ trọng giờ.

Mọi tham số (tỷ trọng, trung bình cùng thứ) chỉ được học trên dữ liệu quá khứ (fit_mask).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

if __name__ == "__main__" and not __package__:  # bấm Run trực tiếp trong IDE: cho phép "from . import ..." hoạt động
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    __package__ = "frn"

from . import config
from .metrics import report

METHODS = ("profile", "hybrid")


@dataclass
class Profile:
    P: np.ndarray           # (n_series, 16) tỷ trọng theo giờ kinh doanh
    base_daily: np.ndarray  # (n_series,) nhu cầu trung bình 6h–22h của ngày đủ hàng
    n_full_days: np.ndarray # (n_series,) số ngày đủ hàng dùng để ước lượng


@dataclass
class RecoveryModel:
    method: str
    prof: Profile
    base_dow: np.ndarray    # (n_series, 7) nhu cầu trung bình ngày đủ hàng theo thứ
    min_share: float = 0.15


def fit_profile(H: np.ndarray, S: np.ndarray, series: np.ndarray, fit_mask: np.ndarray | None = None) -> Profile:
    """Ước lượng tỷ trọng giờ từ các ngày không hết hàng (trong fit_mask)."""
    n_series = int(series.max()) + 1
    Hb, Sb = H[:, config.BUSINESS_HOURS], S[:, config.BUSINESS_HOURS]
    full = ~Sb.any(1)
    if fit_mask is not None:
        full &= fit_mask
    sums = np.zeros((n_series, config.N_BUSINESS_HOURS))
    np.add.at(sums, series[full], Hb[full])
    cnt = np.bincount(series[full], minlength=n_series)
    tot = sums.sum(1)

    glob = Hb[full].sum(0)
    glob = glob / glob.sum() if glob.sum() > 0 else np.full(config.N_BUSINESS_HOURS, 1 / config.N_BUSINESS_HOURS)
    P = np.where(tot[:, None] > 0, sums / np.where(tot > 0, tot, 1)[:, None], glob[None, :])

    base = np.where(cnt > 0, tot / np.maximum(cnt, 1), np.nan)
    # chuỗi không có ngày đủ hàng: lấy trung bình doanh số quan sát được (sẽ thấp hơn thực tế)
    mask_rows = fit_mask if fit_mask is not None else np.ones(len(series), bool)
    obs_mean = pd.Series(Hb[mask_rows].sum(1)).groupby(series[mask_rows]).mean().reindex(range(n_series)).to_numpy()
    base = np.where(np.isnan(base), obs_mean, base)
    base = np.nan_to_num(base, nan=0.0)
    return Profile(P=P, base_daily=base, n_full_days=cnt)


def shrink_profile(prof: Profile, group_of_series: np.ndarray, k: float = 5.0) -> Profile:
    """Co tỷ trọng giờ của chuỗi về tỷ trọng chung của nhóm (ví dụ ngành cấp 3).

    P_moi = (n * P_chuoi + k * P_nhom) / (n + k), với n = số ngày đủ hàng của chuỗi.
    Chuỗi ít ngày đủ hàng (dữ liệu ít, nhiễu) sẽ dựa nhiều hơn vào nhóm.
    """
    n = prof.n_full_days.astype(float)
    Pg = np.zeros_like(prof.P)
    for g in np.unique(group_of_series):
        m = group_of_series == g
        tot = (prof.P[m] * n[m][:, None]).sum(0)
        Pg[m] = tot / tot.sum() if tot.sum() > 0 else prof.P[m].mean(0)
    P = (n[:, None] * prof.P + k * Pg) / (n[:, None] + k)
    return Profile(P=P, base_daily=prof.base_daily, n_full_days=prof.n_full_days)


def fit_dow_base(H: np.ndarray, S: np.ndarray, series: np.ndarray, dow: np.ndarray, prof: Profile,
                 fit_mask: np.ndarray | None = None) -> np.ndarray:
    """Nhu cầu trung bình (6h–22h) của các ngày đủ hàng theo (chuỗi, thứ). Thiếu thì dùng base_daily."""
    n_series = len(prof.base_daily)
    full = ~S[:, config.BUSINESS_HOURS].any(1)
    if fit_mask is not None:
        full &= fit_mask
    y = H[full, config.BUSINESS_HOURS].sum(1)
    sums = np.zeros((n_series, 7))
    cnt = np.zeros((n_series, 7))
    np.add.at(sums, (series[full], dow[full]), y)
    np.add.at(cnt, (series[full], dow[full]), 1)
    return np.where(cnt > 0, sums / np.maximum(cnt, 1), prof.base_daily[:, None])


def fit_model(H: np.ndarray, S: np.ndarray, series: np.ndarray, dow: np.ndarray, group_of_series: np.ndarray,
              method: str = "hybrid", fit_mask: np.ndarray | None = None, k: float = 5.0) -> RecoveryModel:
    """Học các tham số khôi phục (chỉ trên fit_mask)."""
    if method not in METHODS:
        raise ValueError(f"method phải thuộc {METHODS}")
    prof = fit_profile(H, S, series, fit_mask)
    if method == "hybrid":
        prof = shrink_profile(prof, group_of_series, k=k)
    base_dow = fit_dow_base(H, S, series, dow, prof, fit_mask)
    return RecoveryModel(method=method, prof=prof, base_dow=base_dow)


def apply_model(H: np.ndarray, S: np.ndarray, series: np.ndarray, dow: np.ndarray, model: RecoveryModel) -> np.ndarray:
    """Trả về ma trận nhu cầu đã khôi phục D (n_dong, 24)."""
    D = H.copy()
    Hb, Sb = H[:, config.BUSINESS_HOURS], S[:, config.BUSINESS_HOURS]
    idx = np.where(Sb.any(1))[0]
    if len(idx) == 0:
        return D
    s = series[idx]
    P = model.prof.P[s]
    so = Sb[idx]
    share = (P * ~so).sum(1)                      # phần tỷ trọng đã quan sát được
    obs = (Hb[idx] * ~so).sum(1)                  # doanh số các giờ còn hàng
    base = model.prof.base_daily[s]
    ms = model.min_share
    est_profile = np.where(share >= ms, obs / np.maximum(share, 1e-9), np.maximum(base, obs / ms))
    if model.method == "profile":
        total = est_profile
    else:
        bd = model.base_dow[s, dow[idx]]
        total = np.maximum(obs, share * est_profile + (1 - share) * bd)
    missing = np.maximum(total - obs, 0.0)
    miss_share = np.maximum(1 - share, 1e-9)
    fill = missing[:, None] * P * so / miss_share[:, None]
    D[idx, config.BUSINESS_HOURS] = np.where(so, np.maximum(Hb[idx], fill), Hb[idx])
    return D


def recover(H: np.ndarray, S: np.ndarray, series: np.ndarray, prof: Profile, min_share: float = 0.15) -> np.ndarray:
    """Khôi phục theo tỷ trọng giờ với một Profile có sẵn (giữ để tương thích notebook cũ)."""
    model = RecoveryModel(method="profile", prof=prof, base_dow=np.zeros((len(prof.base_daily), 7)), min_share=min_share)
    return apply_model(H, S, series, np.zeros(len(series), dtype=int), model)


def recovered_daily(meta: pd.DataFrame, H: np.ndarray, S: np.ndarray, D: np.ndarray) -> pd.DataFrame:
    """Bảng theo ngày: doanh số quan sát, nhu cầu khôi phục, phần bị mất."""
    out = meta[["series", "store_id", "product_id", "dt"]].copy()
    out["sale_obs"] = H.sum(1)
    out["demand_rec"] = D.sum(1)
    out["lost"] = out["demand_rec"] - out["sale_obs"]
    out["so_hours"] = S[:, config.BUSINESS_HOURS].sum(1)
    return out


def simulate_censoring_eval(H: np.ndarray, S: np.ndarray, series: np.ndarray, dates: np.ndarray,
                            group_of_series: np.ndarray, methods: tuple[str, ...] = METHODS,
                            split_date: str = config.TRAIN_VALID_SPLIT, seed: int = config.SEED) -> dict:
    """Thí nghiệm E1: đánh giá khôi phục khi biết đáp án.

    1. Học tham số từ các ngày trước split_date.
    2. Lấy các ngày KHÔNG hết hàng từ split_date trở đi (biết nhu cầu thật).
    3. Giả lập hết hàng từ giờ c đến hết ngày, c lấy ngẫu nhiên theo phân phối
       giờ hết hàng đầu tiên trong dữ liệu thật.
    4. So nhu cầu khôi phục với doanh số thật (6h–22h).
    """
    rng = np.random.default_rng(seed)
    ngay = pd.to_datetime(pd.Series(dates))
    early = (ngay < pd.Timestamp(split_date)).to_numpy()
    dow = ngay.dt.dayofweek.to_numpy()

    Sb = S[:, config.BUSINESS_HOURS]
    partial = Sb.any(1) & ~Sb.all(1)
    first = Sb[partial].argmax(1)
    first = first[first >= 1]  # cần ít nhất 1 giờ còn hàng
    if len(first) == 0:
        raise ValueError("Không có ngày hết hàng một phần để lấy phân phối giờ hết hàng")

    test = np.where(~early & ~Sb.any(1) & (H[:, config.BUSINESS_HOURS].sum(1) > 0))[0]
    cut = rng.choice(first, size=len(test))
    mask = np.arange(config.N_BUSINESS_HOURS)[None, :] >= cut[:, None]
    Hb = H[test][:, config.BUSINESS_HOURS]
    true_daily = Hb.sum(1)
    true_masked = (Hb * mask).sum(1)
    Ht = H[test].copy()
    Ht[:, config.BUSINESS_HOURS] = np.where(mask, 0.0, Hb)
    St = np.zeros_like(S[test])
    St[:, config.BUSINESS_HOURS] = mask

    out = {"n_test_days": int(len(test)), "split_date": split_date,
           "median_first_stockout_hour": int(np.median(first)) + config.OPEN_HOUR,
           "daily": {"raw_censored": report(Ht[:, config.BUSINESS_HOURS].sum(1), true_daily)},
           "masked_hours_only": {"raw_censored": report(np.zeros_like(true_masked), true_masked)}}
    for m in methods:
        model = fit_model(H, S, series, dow, group_of_series, method=m, fit_mask=early)
        D = apply_model(Ht, St, series[test], dow[test], model)[:, config.BUSINESS_HOURS]
        out["daily"][m] = report(D.sum(1), true_daily)
        out["masked_hours_only"][m] = report((D * mask).sum(1), true_masked)
    return out


if __name__ == "__main__":  # bấm Run trực tiếp trong IDE → in hướng dẫn thay vì báo lỗi
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from frn import gioi_thieu

    gioi_thieu(__file__, __doc__)
