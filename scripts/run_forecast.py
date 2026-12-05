"""Thí nghiệm E2 + E3 – Dự báo nhu cầu NGÀY MAI, cuốn chiếu qua 7 ngày eval.

Ba loại dữ liệu huấn luyện cho cùng một mô hình LightGBM:
    raw     : doanh số quan sát (bị che khi hết hàng)
    profile : nhu cầu khôi phục theo tỷ trọng giờ
    hybrid  : nhu cầu khôi phục theo cách kết hợp (phương pháp chính)

Đánh giá (26/06–02/07/2024), mỗi ngày dự báo cho ngày hôm sau, dùng số liệu thật đến hôm trước:
- Chính: các dòng KHÔNG hết hàng (nhu cầu thật = doanh số quan sát).
- Phụ  : mọi dòng, so với nhu cầu đã khôi phục (chỉ là ước lượng).

Chạy:
    python scripts/run_forecast.py --source sample
    python scripts/run_forecast.py --source full --origin-step 3

Kết quả:
    results/e2_e3_forecast_<source>.json
    results/forecast_eval_<source>.parquet   (dự báo từng phương pháp, dùng cho newsvendor và app)
"""
import argparse
from typing import Any
import time

import numpy as np
import pandas as pd

from common import apply_recovery, daily_table, fit_recovery, load_train_eval, save_json
from frn import config, forecast, metrics

QUANTILES = [0.5, 2 / 3, 0.8]  # ứng với tỷ lệ Co:Cu = 1:1, 1:2, 1:4
# rec = hybrid. "l1" = dữ liệu MỨC 1 (E7): chỉ có doanh số theo ngày, không có thông tin hết hàng
TARGETS = {"raw": "sale_obs", "profile": "demand_profile", "rec": "demand_rec", "l1": "sale_obs"}
WITH_QUANTILES = ("raw", "rec", "l1")
STOCKOUT_FEATURES = ["so_rate7", "so_rate28"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", choices=["sample", "full"], default="sample")
    ap.add_argument("--origin-step", type=int, default=None, help="khoảng cách giữa các ngày gốc huấn luyện")
    ap.add_argument("--skip-lgbm", action="store_true")
    args = ap.parse_args()
    step = args.origin_step or (1 if args.source == "sample" else 3)
    t0 = time.time()

    mt, Ht, St, me, He, Se = load_train_eval(args.source)
    m_prof, m_hyb = fit_recovery(mt, Ht, St, "profile"), fit_recovery(mt, Ht, St, "hybrid")  # chỉ học trên train
    dtr = daily_table(mt, Ht, St, apply_recovery(mt, Ht, St, m_hyb))
    dtr["demand_profile"] = apply_recovery(mt, Ht, St, m_prof).sum(1)
    dev = daily_table(me, He, Se, apply_recovery(me, He, Se, m_hyb))
    dev["demand_profile"] = apply_recovery(me, He, Se, m_prof).sum(1)
    both = pd.concat([dtr, dev], ignore_index=True)
    print(f"Train {len(dtr):,} dòng, eval {len(dev):,} dòng ({time.time()-t0:.0f}s)")

    train_dates = pd.DatetimeIndex(sorted(dtr["dt"].unique()))
    eval_dates = pd.DatetimeIndex(sorted(dev["dt"].unique()))
    eval_origins = [train_dates[-1]] + list(eval_dates[:-1])      # tối hôm trước của mỗi ngày eval
    train_origins = [train_dates[t] for t in range(27, len(train_dates) - 1, step)]

    ev = dev[["series", "dt", "sale_obs", "demand_rec", "so_hours"]].copy()
    instock = ev["so_hours"].to_numpy() == 0

    def test_table(target: str) -> pd.DataFrame:
        te = forecast.make_supervised(both, target, eval_origins, horizon=1)
        te = (te.merge(ev[["series", "dt"]].reset_index(), on=["series", "dt"])
              .sort_values("index").drop(columns="index").reset_index(drop=True))
        assert len(te) == len(ev), "Bảng dự báo không khớp số dòng eval"
        return te

    preds = {}
    te_raw = test_table("sale_obs")
    preds["last7_raw"] = te_raw["y_mean7"].to_numpy()      # đặt bằng trung bình 7 ngày gần nhất (cách phổ biến)
    preds["snaive_raw"] = te_raw["y_lag7"].to_numpy()      # cùng thứ tuần trước

    if not args.skip_lgbm:
        print(f"LightGBM: {len(train_origins)} ngày gốc huấn luyện, dự báo 1 ngày tới, cuốn chiếu {len(eval_origins)} ngày")
        for tag, col in TARGETS.items():
            tr_df = forecast.make_supervised(dtr, col, train_origins, horizon=1)
            te_df = te_raw if col == "sale_obs" else test_table(col)
            if tag == "l1":  # mức 1: bỏ mọi đặc trưng về hết hàng
                tr_df, te_df = tr_df.drop(columns=STOCKOUT_FEATURES), te_df.drop(columns=STOCKOUT_FEATURES)
            preds[f"lgbm_{tag}"] = forecast.predict(forecast.fit_lgbm(tr_df), te_df)
            if tag in WITH_QUANTILES:
                for a in QUANTILES:
                    preds[f"lgbm_q{a:.3f}_{tag}"] = forecast.predict(forecast.fit_lgbm(tr_df, objective="quantile", alpha=a), te_df)
            print(f"  xong mục tiêu {tag} ({time.time()-t0:.0f}s)")

    res: dict[str, Any] = {"source": args.source, "horizon_days": 1, "n_eval_rows": int(len(ev)),
           "n_instock_rows": int(instock.sum()), "methods": {}}
    for k, p in preds.items():
        if "_q" in k:
            continue
        p = np.nan_to_num(p, nan=0.0)
        res["methods"][k] = {
            "instock_vs_sales": metrics.report(p[instock], ev["sale_obs"].to_numpy()[instock]),
            "all_vs_recovered": metrics.report(p, ev["demand_rec"].to_numpy()),
        }
    for a in QUANTILES:  # độ phủ của phân vị trên ngày đủ hàng
        for tag in WITH_QUANTILES:
            k = f"lgbm_q{a:.3f}_{tag}"
            if k in preds:
                res.setdefault("quantile_coverage", {})[k] = float(np.mean(ev["sale_obs"].to_numpy()[instock] <= preds[k][instock]))
    out = save_json(res, f"e2_e3_forecast_{args.source}.json")
    for k, p in preds.items():
        ev[k] = p
    ev.to_parquet(config.RESULTS_DIR / f"forecast_eval_{args.source}.parquet", index=False)

    print("\nPhương pháp          | WAPE (ngày đủ hàng) | WPE     | WAPE (so với nhu cầu khôi phục)")
    for k, v in res["methods"].items():
        a, b = v["instock_vs_sales"], v["all_vs_recovered"]
        print(f"{k:21s}| {a['WAPE']:>18.1%} | {a['WPE']:+.1%} | {b['WAPE']:.1%}")
    for k, v in res.get("quantile_coverage", {}).items():
        print(f"  độ phủ {k}: {v:.1%}")
    print(f"Đã lưu {out.name} ({time.time()-t0:.0f}s)")


if __name__ == "__main__":
    main()
