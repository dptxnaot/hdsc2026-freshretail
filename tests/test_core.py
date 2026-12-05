"""Kiểm tra nhanh các hàm lõi trên dữ liệu tự tạo (không cần file dữ liệu thật)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))  # để bấm Run trực tiếp cũng tìm thấy frn
from frn import config, metrics, newsvendor, recovery  # noqa: E402


def test_wape_wpe():
    true = np.array([10, 10, 0])
    pred = np.array([8, 12, 1])
    assert metrics.wape(pred, true) == pytest.approx(5 / 20)
    assert metrics.wpe(pred, true) == pytest.approx(1 / 20)


def _toy(n_days=20, cut_hour=14):
    """1 chuỗi, profile cố định; ngày cuối hết hàng từ cut_hour."""
    prof = np.zeros(24)
    prof[config.BUSINESS_HOURS] = np.linspace(1, 2, config.N_BUSINESS_HOURS)
    prof /= prof.sum()
    H = np.tile(prof * 10, (n_days, 1))  # nhu cầu mỗi ngày = 10
    S = np.zeros_like(H, dtype=bool)
    S[-1, cut_hour:config.CLOSE_HOUR] = True
    H[-1, cut_hour:config.CLOSE_HOUR] = 0
    return H, S, np.zeros(n_days, dtype=int)


def test_recover_exact_when_profile_known():
    H, S, series = _toy()
    prof = recovery.fit_profile(H, S, series)
    D = recovery.recover(H, S, series, prof)
    assert D[-1].sum() == pytest.approx(10.0)
    np.testing.assert_allclose(D[:-1], H[:-1])  # ngày đủ hàng giữ nguyên


def test_recover_fallback_when_almost_full_day_stockout():
    H, S, series = _toy(cut_hour=config.OPEN_HOUR + 1)  # chỉ còn hàng 1 giờ
    prof = recovery.fit_profile(H, S, series)
    D = recovery.recover(H, S, series, prof, min_share=0.15)
    assert D[-1].sum() == pytest.approx(10.0)  # dùng base_daily = 10


def test_simulated_eval_beats_raw():
    rng = np.random.default_rng(0)
    n_series, n_days = 30, 60
    dates = np.tile(pd.date_range("2024-04-01", periods=n_days).values, n_series)
    series = np.repeat(np.arange(n_series), n_days)
    prof = np.zeros(24)
    prof[config.BUSINESS_HOURS] = rng.uniform(0.5, 1.5, config.N_BUSINESS_HOURS)
    prof /= prof.sum()
    level = rng.uniform(5, 20, n_series)[series]
    H = rng.poisson(level[:, None] * prof[None, :]).astype(float)
    S = np.zeros_like(H, dtype=bool)
    so = rng.random(len(H)) < 0.4
    cut = rng.integers(config.OPEN_HOUR + 3, config.CLOSE_HOUR - 1, len(H))
    for i in np.where(so)[0]:
        S[i, cut[i]:config.CLOSE_HOUR] = True
        H[i, cut[i]:config.CLOSE_HOUR] = 0
    res = recovery.simulate_censoring_eval(H, S, series, dates, np.zeros(n_series, int), split_date="2024-05-01")
    for m in ("profile", "hybrid"):
        assert res["daily"][m]["WAPE"] < res["daily"]["raw_censored"]["WAPE"]
        assert abs(res["daily"][m]["WPE"]) < abs(res["daily"]["raw_censored"]["WPE"])


def test_hybrid_uses_weekday_mean_when_stockout_is_early():
    """Hết hàng gần như từ đầu ngày: cách kết hợp phải dựa vào trung bình cùng thứ."""
    n_days = 28
    dates = pd.date_range("2024-04-01", periods=n_days)
    dow = dates.dayofweek.to_numpy()
    prof = np.zeros(24)
    prof[config.BUSINESS_HOURS] = 1 / config.N_BUSINESS_HOURS
    level = np.where(dow >= 5, 20.0, 10.0)           # cuối tuần bán gấp đôi
    H = level[:, None] * prof[None, :]
    S = np.zeros_like(H, dtype=bool)
    S[-1, config.OPEN_HOUR + 1:config.CLOSE_HOUR] = True   # ngày cuối (CN) hết hàng từ 7h
    H[-1, config.OPEN_HOUR + 1:config.CLOSE_HOUR] = 0
    series = np.zeros(n_days, int)
    m = recovery.fit_model(H, S, series, dow, np.zeros(1, int), method="hybrid")
    D = recovery.apply_model(H, S, series, dow, m)
    assert D[-1].sum() == pytest.approx(20.0, rel=0.05)   # gần nhu cầu Chủ nhật, không phải trung bình chung
    assert np.all(D[-1] >= H[-1])                          # không thấp hơn doanh số đã quan sát


def test_one_day_ahead_features_use_only_past():
    """Với horizon=1, y_last là nhu cầu của chính ngày gốc (lag 1) và nhãn là ngày hôm sau."""
    from frn import forecast
    dates = pd.date_range("2024-04-01", periods=40)
    daily = pd.DataFrame({"series": 0, "dt": dates, "y": np.arange(40.0), "stockout_ratio": 0.0})
    for c in forecast.FUTURE_COLS:
        daily[c] = 0.0
    for c in forecast.STATIC_COLS:
        daily[c] = 1
    sup = forecast.make_supervised(daily, "y", [dates[30]], horizon=1)
    assert len(sup) == 1
    assert sup["y_last"].iat[0] == 30.0 and sup["y"].iat[0] == 31.0
    assert sup["y_lag7"].iat[0] == 24.0


def test_newsvendor():
    assert newsvendor.critical_ratio(cu=4, co=1) == pytest.approx(0.8)
    q = newsvendor.order_from_quantiles({0.5: np.array([10.0]), 0.8: np.array([16.0])}, cu=2, co=1)
    assert q[0] == pytest.approx(10 + (2 / 3 - 0.5) / 0.3 * 6)
    r = newsvendor.simulate([10, 10], [8, 12], cu=2, co=1)
    assert r["fill_rate"] == pytest.approx(18 / 20)
    assert r["cost"] == pytest.approx(2 * 2 + 1 * 2)


def test_rho_ds_negative_for_censored_sales():
    s = np.repeat([0, 1], 10)
    sr = np.tile(np.linspace(0, 0.9, 10), 2)
    sales = 10 * (1 - sr)  # càng hết hàng nhiều, doanh số càng thấp
    assert metrics.rho_ds(s, sr, sales) < -0.9


if __name__ == "__main__":  # bấm Run trong IDE → chạy bộ kiểm thử bằng pytest
    raise SystemExit(pytest.main([__file__, "-q"]))
