"""BƯỚC 4 – Khôi phục nhu cầu bị che khi hết hàng, đọc và ghi trong kho DuckDB.

Đọc  : silver.hourly (mảng 24 giờ), silver.fact_daily, silver.dim_series, silver.dim_product
Học  : tham số khôi phục CHỈ trên split = 'train' (tỷ trọng giờ, trung bình cùng thứ)
Ghi  : silver.demand      1 dòng = 1 chuỗi × 1 ngày: sale_obs, demand_rec (kết hợp), demand_profile, lost
       ml.run_log, ml.metrics   kết quả E1 (giả lập che dữ liệu) có mã lần chạy

Chạy (sau p2_tien_xu_ly.py):
    python pipeline/p3_khoi_phuc.py
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "pipeline"))
from frn import config, metrics, recovery  # noqa: E402
from kho import connect, log_run, new_run_id, save_metrics, to_numpy_lists  # noqa: E402


def main():
    t0 = time.time()
    run_id = new_run_id()
    con = connect()

    meta = con.execute("""
        SELECT f.split, f.series_id, f.date, f.dow, f.sale_obs, f.so_hours, p.third_category_id
        FROM silver.fact_daily f
        JOIN silver.dim_series s USING (series_id)
        JOIN silver.dim_product p ON p.product_id = s.product_id
        ORDER BY f.series_id, f.date""").df()
    H = to_numpy_lists(con, "SELECT hours_sale FROM silver.hourly ORDER BY series_id, date", float)
    S = to_numpy_lists(con, "SELECT hours_so FROM silver.hourly ORDER BY series_id, date", bool)
    assert len(H) == len(meta)
    print(f"[{time.time()-t0:4.0f}s] Đọc {len(meta):,} dòng từ kho")

    series = meta["series_id"].to_numpy()
    dow = meta["dow"].to_numpy().astype(int)
    train = (meta["split"] == "train").to_numpy()
    group = meta.drop_duplicates("series_id").sort_values("series_id")["third_category_id"].to_numpy()

    # ---- E1: đánh giá bằng giả lập che dữ liệu (chỉ trên train)
    e1 = recovery.simulate_censoring_eval(H[train], S[train], series[train], meta.loc[train, "date"].to_numpy(), group)
    print(f"[{time.time()-t0:4.0f}s] E1 xong ({e1['n_test_days']:,} ngày giả lập)")
    rows = []
    for method, r in e1["daily"].items():
        for k in ("WAPE", "WPE"):
            rows.append(("E1_khoi_phuc", method, "ca_ngay", k, r[k]))
    for method, r in e1["masked_hours_only"].items():
        rows.append(("E1_khoi_phuc", method, "gio_bi_che", "WAPE", r["WAPE"]))

    # ---- Khôi phục cho train + eval, tham số học trên train
    out = meta[["split", "series_id", "date", "sale_obs", "so_hours"]].copy()
    for method, col in [("profile", "demand_profile"), ("hybrid", "demand_rec")]:
        model = recovery.fit_model(H, S, series, dow, group, method=method, fit_mask=train)
        out[col] = recovery.apply_model(H, S, series, dow, model).sum(1)
    out["lost"] = out["demand_rec"] - out["sale_obs"]
    print(f"[{time.time()-t0:4.0f}s] Khôi phục xong")

    sr = out["so_hours"] / config.N_BUSINESS_HOURS
    tr = out[train]
    for method, col in [("profile", "demand_profile"), ("hybrid", "demand_rec")]:
        rows.append(("E1_khoi_phuc", method, "train", "ty_le_nhu_cau_bi_mat",
                     float((tr[col] - tr["sale_obs"]).sum() / tr[col].sum())))
        rows.append(("E1_khoi_phuc", method, "train", "rho_DS",
                     metrics.rho_ds(tr["series_id"], sr[train], tr[col], weight=tr["sale_obs"])))
    rows.append(("E1_khoi_phuc", "raw", "train", "rho_DS", metrics.rho_ds(tr["series_id"], sr[train], tr["sale_obs"])))

    con.execute("CREATE OR REPLACE TABLE silver.demand AS SELECT * FROM out")
    save_metrics(con, run_id, rows)
    log_run(con, run_id, "p3_khoi_phuc", time.time() - t0,
            {"method_chinh": "hybrid", "fit": "train", "n_test_days_E1": e1["n_test_days"]})
    con.close()

    m = pd.DataFrame(rows, columns=["thi_nghiem", "phuong_phap", "pham_vi", "chi_so", "gia_tri"])
    print("\nKết quả (đã ghi vào ml.metrics):")
    print(m.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print(f"\n[{time.time()-t0:4.0f}s] XONG Bước 4 · run_id {run_id} · silver.demand {len(out):,} dòng")


if __name__ == "__main__":
    main()
