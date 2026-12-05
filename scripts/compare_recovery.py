"""So sánh các cách khôi phục nhu cầu (bước ⑤ của tiền xử lý) trên cùng một bộ giả lập E1.

Giả lập giống run_recovery.py: tỷ trọng học từ 59 ngày đầu, che dữ liệu ở các ngày đủ hàng
của 31 ngày cuối từ một giờ ngẫu nhiên (theo phân phối giờ hết hàng thật), rồi so với đáp án.

Chạy:
    python scripts/compare_recovery.py --source full
Kết quả: results/e1_compare_<source>.json
"""
import argparse
import time

import numpy as np
import pandas as pd

from common import save_json
from frn import config, io, metrics, recovery


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", choices=["sample", "full"], default="sample")
    ap.add_argument("--seed", type=int, default=config.SEED)
    args = ap.parse_args()
    t0 = time.time()
    meta, H, S = io.load(args.source)
    series = meta["series"].to_numpy()
    dates = meta["dt"]
    early = (dates < pd.Timestamp(config.TRAIN_VALID_SPLIT)).to_numpy()
    cat3 = meta.drop_duplicates("series").sort_values("series")["third_category_id"].to_numpy()

    # ---- dựng bộ giả lập (cùng seed với run_recovery.py)
    rng = np.random.default_rng(args.seed)
    Sb, Hb_all = S[:, config.BUSINESS_HOURS], H[:, config.BUSINESS_HOURS]
    partial = Sb.any(1) & ~Sb.all(1)
    first = Sb[partial].argmax(1)
    first = first[first >= 1]
    test = np.where(~early & ~Sb.any(1) & (Hb_all.sum(1) > 0))[0]
    cut = rng.choice(first, size=len(test))
    mask = np.arange(config.N_BUSINESS_HOURS)[None, :] >= cut[:, None]
    Hb = Hb_all[test]
    true = Hb.sum(1)
    obs = np.where(mask, 0.0, Hb).sum(1)
    Ht = H[test].copy()
    Ht[:, config.BUSINESS_HOURS] = np.where(mask, 0.0, Hb)
    St = np.zeros_like(S[test])
    St[:, config.BUSINESS_HOURS] = mask
    s_test = series[test]
    print(f"Giả lập: {len(test):,} ngày ({time.time()-t0:.0f}s)")

    # ---- các đại lượng học từ 59 ngày đầu
    prof = recovery.fit_profile(H, S, series, fit_mask=early)
    full_early = early & ~Sb.any(1)
    dow = dates.dt.dayofweek.to_numpy()
    base_dow = (pd.DataFrame({"s": series[full_early], "d": dow[full_early], "y": Hb_all[full_early].sum(1)})
                .groupby(["s", "d"]).y.mean())
    key = pd.MultiIndex.from_arrays([s_test, dow[test]])
    bd = base_dow.reindex(key).to_numpy()
    bd = np.where(np.isnan(bd), prof.base_daily[s_test], bd)

    def totals(p: recovery.Profile):
        D = recovery.recover(Ht, St, s_test, p)
        return D[:, config.BUSINESS_HOURS].sum(1)

    share_series = (prof.P[s_test] * ~mask).sum(1)
    est = {
        "1_khong_khoi_phuc": obs,
        "2_tb_ngay_du_hang_cua_chuoi": np.maximum(obs, prof.base_daily[s_test]),
        "3_tb_cung_thu_cua_chuoi": np.maximum(obs, bd),
        "4_ty_trong_gio_theo_nganh": totals(recovery.shrink_profile(prof, cat3, k=1e9)),
        "5_ty_trong_gio_theo_chuoi": totals(prof),
        "6_ty_trong_gio_co_ve_nganh_k5": totals(recovery.shrink_profile(prof, cat3, k=5)),
        "7_ty_trong_gio_co_ve_nganh_k20": totals(recovery.shrink_profile(prof, cat3, k=20)),
    }
    # 8: kết hợp – càng quan sát được nhiều giờ càng tin tỷ số, ngược lại tin trung bình cùng thứ
    p6 = est["6_ty_trong_gio_co_ve_nganh_k5"]
    w = np.clip(share_series, 0, 1)
    est["8_ket_hop_ty_trong_va_tb_cung_thu"] = np.maximum(obs, w * p6 + (1 - w) * bd)
    print(f"Xong ước lượng ({time.time()-t0:.0f}s)")

    # ---- nhóm để phân tích
    vol = prof.base_daily[s_test]
    low = vol <= np.median(prof.base_daily)
    early_cut = cut + config.OPEN_HOUR < 14
    groups = {"tat_ca": np.ones(len(test), bool), "ban_cham": low, "ban_nhanh": ~low,
              "het_hang_truoc_14h": early_cut, "het_hang_tu_14h": ~early_cut}

    res = {"n_test_days": int(len(test)), "methods": {}}
    for name, e in est.items():
        res["methods"][name] = {g: metrics.report(e[m], true[m]) for g, m in groups.items()}
    save_json(res, f"e1_compare_{args.source}_seed{args.seed}.json")

    print(f"\n{'Phương pháp':38s} {'WAPE':>7s} {'WPE':>7s} | {'chậm':>6s} {'nhanh':>6s} | {'<14h':>6s} {'≥14h':>6s}")
    for name, r in res["methods"].items():
        print(f"{name:38s} {r['tat_ca']['WAPE']:7.1%} {r['tat_ca']['WPE']:+7.1%} | "
              f"{r['ban_cham']['WAPE']:6.1%} {r['ban_nhanh']['WAPE']:6.1%} | "
              f"{r['het_hang_truoc_14h']['WAPE']:6.1%} {r['het_hang_tu_14h']['WAPE']:6.1%}")
    print(f"({time.time()-t0:.0f}s)")


if __name__ == "__main__":
    main()
