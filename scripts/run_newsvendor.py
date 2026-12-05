"""Thí nghiệm E6 – So sánh chính sách đặt hàng.

Cần chạy run_forecast.py trước (không dùng --skip-lgbm).

Ba chính sách:
    (a) Đặt bằng trung bình doanh số 7 ngày gần nhất (cách làm phổ biến)
    (b) Newsvendor trên dự báo phân vị học từ doanh số THÔ
    (c) Newsvendor trên dự báo phân vị học từ nhu cầu ĐÃ KHÔI PHỤC
    (d) E7 – Newsvendor khi chỉ có dữ liệu MỨC 1 (doanh số ngày, không biết hết hàng)

"Nhu cầu thật" trên eval = nhu cầu đã khôi phục (ước lượng). Đây là giả định;
bảng phụ chỉ tính các ngày không hết hàng.

Chạy:
    python scripts/run_newsvendor.py --source sample
"""
import argparse

import pandas as pd

from common import save_json
from frn import config, newsvendor

RATIOS = {"1:1": (1.0, 1.0), "1:2": (2.0, 1.0), "1:4": (4.0, 1.0)}  # Co:Cu -> (cu, co)
QCOL = {"1:1": "0.500", "1:2": "0.667", "1:4": "0.800"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", choices=["sample", "full"], default="sample")
    args = ap.parse_args()
    ev = pd.read_parquet(config.RESULTS_DIR / f"forecast_eval_{args.source}.parquet")
    if not any(c.startswith("lgbm_q") for c in ev.columns):
        raise SystemExit("Chưa có dự báo phân vị. Chạy run_forecast.py không kèm --skip-lgbm trước.")

    res = {}
    print("Co:Cu | Chính sách            | Đáp ứng | Hàng thừa | Chi phí tương đối")
    for name, (cu, co) in RATIOS.items():
        q = QCOL[name]
        policies = {
            "a_trung_binh_7_ngay": ev["last7_raw"],
            "b_newsvendor_tho": ev[f"lgbm_q{q}_raw"],
            "c_newsvendor_khoi_phuc": ev[f"lgbm_q{q}_rec"],
        }
        if f"lgbm_q{q}_l1" in ev:  # E7: dữ liệu mức 1 (không có thông tin hết hàng)
            policies["d_newsvendor_muc1"] = ev[f"lgbm_q{q}_l1"]
        res[name] = {}
        base = None
        for pname, order in policies.items():
            r = newsvendor.simulate(order, ev["demand_rec"], cu, co)
            instock = ev["so_hours"] == 0
            r["instock_only"] = newsvendor.simulate(order[instock], ev.loc[instock, "sale_obs"], cu, co)
            base = base or r["cost"]
            r["cost_vs_a"] = r["cost"] / base
            res[name][pname] = r
            print(f"{name:5s} | {pname:22s}| {r['fill_rate']:6.1%} | {r['leftover_rate']:8.1%} | {r['cost_vs_a']:.2f}")
    out = save_json(res, f"e6_newsvendor_{args.source}.json")
    print(f"Đã lưu {out.name}")


if __name__ == "__main__":
    main()
