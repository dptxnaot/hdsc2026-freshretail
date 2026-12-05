"""Bước 3 – Lượng đặt hàng tối ưu (bài toán newsvendor).

Đặt q đơn vị cho một ngày, nhu cầu thật là d:
- thừa  max(q - d, 0) → hàng hư, chi phí Co mỗi đơn vị
- thiếu max(d - q, 0) → mất bán, chi phí Cu mỗi đơn vị
Lượng đặt tối ưu là phân vị q* = Cu / (Cu + Co) của phân phối nhu cầu.

Dữ liệu không có giá và chi phí thật, nên chỉ dùng TỶ LỆ Co:Cu và phân tích độ nhạy.
"""
from __future__ import annotations

import numpy as np
from scipy.stats import norm


def critical_ratio(cu: float, co: float) -> float:
    return cu / (cu + co)


def order_normal(mean, sigma, cu: float, co: float):
    """Lượng đặt khi giả định nhu cầu ~ Normal(mean, sigma)."""
    z = norm.ppf(critical_ratio(cu, co))
    return np.clip(np.asarray(mean) + z * np.asarray(sigma), 0, None)


def order_from_quantiles(quantile_preds: dict[float, np.ndarray], cu: float, co: float):
    """Nội suy tuyến tính giữa các dự báo phân vị (ví dụ từ LightGBM quantile)."""
    alphas = np.array(sorted(quantile_preds))
    Q = np.vstack([quantile_preds[a] for a in alphas])  # (n_alpha, n)
    r = critical_ratio(cu, co)
    r = np.clip(r, alphas[0], alphas[-1])
    j = np.searchsorted(alphas, r)
    if alphas[min(j, len(alphas) - 1)] == r:
        return np.clip(Q[min(j, len(alphas) - 1)], 0, None)
    lo, hi = alphas[j - 1], alphas[j]
    w = (r - lo) / (hi - lo)
    return np.clip((1 - w) * Q[j - 1] + w * Q[j], 0, None)


def simulate(order, demand, cu: float, co: float) -> dict:
    """Mô phỏng kết quả của một chính sách đặt hàng."""
    q, d = np.asarray(order, float), np.asarray(demand, float)
    sold = np.minimum(q, d)
    leftover = np.maximum(q - d, 0)
    short = np.maximum(d - q, 0)
    return {
        "fill_rate": float(sold.sum() / d.sum()),          # tỷ lệ nhu cầu được đáp ứng
        "leftover_rate": float(leftover.sum() / q.sum()) if q.sum() > 0 else 0.0,  # tỷ lệ hàng thừa
        "short_units": float(short.sum()),
        "leftover_units": float(leftover.sum()),
        "cost": float(cu * short.sum() + co * leftover.sum()),
    }


if __name__ == "__main__":  # bấm Run trực tiếp trong IDE → in hướng dẫn thay vì báo lỗi
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from frn import gioi_thieu

    gioi_thieu(__file__, __doc__)
