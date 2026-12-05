"""Thí nghiệm E1 – Khôi phục nhu cầu bị che khi hết hàng.

So sánh: giữ nguyên doanh số bị che / tỷ trọng giờ ("profile") / kết hợp ("hybrid", phương pháp chính).

Chạy:
    python scripts/run_recovery.py --source sample   # nhanh, 3 cửa hàng
    python scripts/run_recovery.py --source full     # toàn bộ 4,5 triệu dòng

Kết quả:
    results/e1_recovery_<source>.json        chỉ số đánh giá
    results/recovered_train_<source>.parquet bảng theo ngày: doanh số quan sát, nhu cầu khôi phục (hybrid)
"""
import argparse
import time

from common import apply_recovery, daily_table, fit_recovery, group_of_series, load_train_eval, save_json
from frn import config, metrics, recovery


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", choices=["sample", "full"], default="sample")
    args = ap.parse_args()
    t0 = time.time()

    meta, H, S, *_ = load_train_eval(args.source)
    print(f"Đã đọc {len(meta):,} dòng, {meta['series'].nunique():,} chuỗi ({time.time()-t0:.0f}s)")

    # E1: đánh giá bằng giả lập che dữ liệu ở ngày còn hàng
    e1 = recovery.simulate_censoring_eval(H, S, meta["series"].to_numpy(), meta["dt"].to_numpy(), group_of_series(meta))

    # Khôi phục cho toàn bộ train (tham số học từ chính train)
    D_prof = apply_recovery(meta, H, S, fit_recovery(meta, H, S, "profile"))
    D_hyb = apply_recovery(meta, H, S, fit_recovery(meta, H, S, "hybrid"))
    daily = daily_table(meta, H, S, D_hyb)
    daily["demand_profile"] = D_prof.sum(1)

    e1["full_train"] = {}
    for name, col in [("profile", "demand_profile"), ("hybrid", "demand_rec")]:
        e1["full_train"][name] = {
            "lost_demand_share": float((daily[col] - daily["sale_obs"]).sum() / daily[col].sum()),
            "rho_DS": metrics.rho_ds(daily["series"], daily["stockout_ratio"], daily[col], weight=daily["sale_obs"]),
        }
    e1["full_train"]["rho_DS_raw_sales"] = metrics.rho_ds(daily["series"], daily["stockout_ratio"], daily["sale_obs"])

    out_json = save_json(e1, f"e1_recovery_{args.source}.json")
    out_pq = config.RESULTS_DIR / f"recovered_train_{args.source}.parquet"
    daily.to_parquet(out_pq, index=False)

    print(f"\nE1 – {e1['n_test_days']:,} ngày kiểm tra (giờ hết hàng đầu tiên trung vị {e1['median_first_stockout_hour']}h)")
    for k, v in e1["daily"].items():
        print(f"  Cả ngày  | {k:13s}: WAPE {v['WAPE']:.1%}  WPE {v['WPE']:+.1%}")
    ft = e1["full_train"]
    for m in ("profile", "hybrid"):
        print(f"Toàn bộ train | {m:8s}: nhu cầu bị mất {ft[m]['lost_demand_share']:.1%}  rho_DS {ft[m]['rho_DS']:+.2f}")
    print(f"rho_DS doanh số thô: {ft['rho_DS_raw_sales']:+.2f}")
    print(f"Đã lưu {out_json.name}, {out_pq.name} ({time.time()-t0:.0f}s)")


if __name__ == "__main__":
    main()
