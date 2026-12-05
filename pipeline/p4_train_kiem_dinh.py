"""BƯỚC 5 – Train và kiểm định, đọc dữ liệu từ kho DuckDB, ghi kết quả ngược vào kho.

Dự báo: nhu cầu NGÀY MAI, cuốn chiếu qua 7 ngày eval (mỗi tối dùng số liệu thật đến hết hôm đó).
Mô hình: LightGBM toàn cục, học trên 4 loại dữ liệu
    raw     : doanh số quan sát (bị che khi hết hàng)
    profile : nhu cầu khôi phục theo tỷ trọng giờ
    rec     : nhu cầu khôi phục theo cách kết hợp (phương pháp chính)
    l1      : E7 – dữ liệu MỨC 1: chỉ doanh số ngày, bỏ mọi đặc trưng về hết hàng
Kiểm định:
    E2/E3 WAPE, WPE trên ngày eval ĐỦ HÀNG (nhu cầu thật = doanh số quan sát); độ phủ phân vị
    E6    newsvendor: 4 chính sách × 3 tỷ lệ chi phí
    Bootstrap theo cửa hàng (1.000 lần) cho các chênh lệch chính; kết quả theo nhóm hàng
Ghi:
    ml.forecast, ml.metrics, ml.run_log trong kho; results/p4_*.json; results/forecast_eval_full.parquet (cho app)

Chạy (sau p3_khoi_phuc.py):
    python pipeline/p4_train_kiem_dinh.py               # toàn bộ dữ liệu
    python pipeline/p4_train_kiem_dinh.py --stores 30   # thử nhanh trên 30 cửa hàng
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "pipeline"))
from frn import config, forecast, metrics, newsvendor  # noqa: E402
from kho import connect, log_run, new_run_id, save_metrics  # noqa: E402

QUANTILES = [0.5, 2 / 3, 0.8]
RATIOS = {"1:1": (1.0, 1.0, 0.5), "1:2": (2.0, 1.0, 2 / 3), "1:4": (4.0, 1.0, 0.8)}  # Co:Cu -> (cu, co, phân vị)
TARGETS = {"raw": "sale_obs", "profile": "demand_profile", "rec": "demand_rec", "l1": "sale_obs"}
WITH_Q = ("raw", "rec", "l1")
STOCKOUT_FEATURES = ["so_rate7", "so_rate28"]
B = 1000


def load_daily(con, stores: int | None) -> pd.DataFrame:
    flt = f"WHERE f.store_id IN (SELECT store_id FROM silver.dim_store ORDER BY store_id LIMIT {stores})" if stores else ""
    df = con.execute(f"""
        SELECT f.split, f.series_id AS series, f.store_id, f.date AS dt, f.so_hours,
               d.sale_obs, d.demand_rec, d.demand_profile,
               f.so_hours / {config.N_BUSINESS_HOURS} AS stockout_ratio,
               coalesce(f.discount_depth, 0) AS discount_depth, f.activity_flag, f.is_weekend, f.is_holiday,
               f.precpt, f.avg_temperature, f.avg_humidity, f.avg_wind_level,
               st.city_id, p.first_category_id, p.second_category_id, p.third_category_id,
               a.velocity_group, a.sb_class, a.stockout_day_rate_train
        FROM silver.fact_daily f
        JOIN silver.demand d USING (series_id, date)
        JOIN silver.dim_series s USING (series_id)
        JOIN silver.dim_store st ON st.store_id = f.store_id
        JOIN silver.dim_product p ON p.product_id = s.product_id
        JOIN silver.series_attr a USING (series_id)
        {flt}
        ORDER BY series, dt""").df()
    df["dt"] = pd.to_datetime(df["dt"])
    if stores:  # đánh lại mã chuỗi liên tục cho tập con
        df["series"] = df.groupby("series").ngroup()
    return df


def store_bootstrap(stores: np.ndarray, parts: dict, seed: int = config.SEED) -> dict:
    """parts: tên -> (tử số theo dòng, mẫu số theo dòng). Trả về khoảng tin cậy 95% của tỷ số
    và của chênh lệch giữa các cặp, lấy mẫu lại theo CỬA HÀNG."""
    u, inv = np.unique(stores, return_inverse=True)
    rng = np.random.default_rng(seed)
    W = rng.multinomial(len(u), np.full(len(u), 1 / len(u)), size=B)  # (B, số cửa hàng)
    sums = {k: (np.bincount(inv, num, len(u)), np.bincount(inv, den, len(u))) for k, (num, den) in parts.items()}
    boot = {k: (W @ n) / (W @ d) for k, (n, d) in sums.items()}
    return boot


def ci(x):
    return [float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stores", type=int, default=None)
    ap.add_argument("--origin-step", type=int, default=3)
    args = ap.parse_args()
    t0 = time.time()
    run_id = new_run_id()
    con = connect()
    daily = load_daily(con, args.stores)
    dtr, dev = daily[daily.split == "train"].reset_index(drop=True), daily[daily.split == "eval"].reset_index(drop=True)
    print(f"[{time.time()-t0:5.0f}s] Đọc từ kho: train {len(dtr):,}, eval {len(dev):,} dòng, {daily.series.nunique():,} chuỗi")

    train_dates = pd.DatetimeIndex(sorted(dtr.dt.unique()))
    eval_dates = pd.DatetimeIndex(sorted(dev.dt.unique()))
    eval_origins = [train_dates[-1]] + list(eval_dates[:-1])
    train_origins = [train_dates[t] for t in range(27, len(train_dates) - 1, args.origin_step)]
    ev = dev[["series", "store_id", "dt", "sale_obs", "demand_rec", "so_hours",
              "velocity_group", "sb_class", "stockout_day_rate_train"]].copy()
    instock = ev.so_hours.to_numpy() == 0
    y = ev.sale_obs.to_numpy()

    def test_table(col):
        te = forecast.make_supervised(daily, col, eval_origins, horizon=1)
        te = (te.merge(ev[["series", "dt"]].reset_index(), on=["series", "dt"])
              .sort_values("index").drop(columns="index").reset_index(drop=True))
        assert len(te) == len(ev)
        return te

    preds = {}
    te_raw = test_table("sale_obs")
    preds["last7_raw"] = np.nan_to_num(te_raw.y_mean7.to_numpy())
    preds["snaive_raw"] = np.nan_to_num(te_raw.y_lag7.to_numpy())
    print(f"[{time.time()-t0:5.0f}s] LightGBM: {len(train_origins)} ngày gốc huấn luyện")
    for tag, col in TARGETS.items():
        tr_df = forecast.make_supervised(dtr, col, train_origins, horizon=1)
        te_df = te_raw if col == "sale_obs" else test_table(col)
        if tag == "l1":
            tr_df, te_df = tr_df.drop(columns=STOCKOUT_FEATURES), te_df.drop(columns=STOCKOUT_FEATURES)
        preds[f"lgbm_{tag}"] = forecast.predict(forecast.fit_lgbm(tr_df), te_df)
        if tag in WITH_Q:
            for a in QUANTILES:
                preds[f"lgbm_q{a:.3f}_{tag}"] = forecast.predict(forecast.fit_lgbm(tr_df, objective="quantile", alpha=a), te_df)
        print(f"[{time.time()-t0:5.0f}s]   xong {tag} ({len(tr_df):,} dòng huấn luyện)")

    rows, res = [], {"run_id": run_id, "stores": args.stores or "all", "n_eval": int(len(ev)), "n_instock": int(instock.sum())}
    # ---- E2/E3: độ chính xác
    res["accuracy"] = {}
    for k, p in preds.items():
        if "_q" in k:
            continue
        r = metrics.report(p[instock], y[instock])
        res["accuracy"][k] = r
        rows += [("E2_du_bao", k, "eval_du_hang", "WAPE", r["WAPE"]), ("E2_du_bao", k, "eval_du_hang", "WPE", r["WPE"])]
    res["coverage"] = {k: float(np.mean(y[instock] <= p[instock])) for k, p in preds.items() if "_q" in k}
    rows += [("E2_du_bao", k, "eval_du_hang", "do_phu", v) for k, v in res["coverage"].items()]

    # ---- Bootstrap theo cửa hàng (chỉ ngày đủ hàng)
    st = ev.store_id.to_numpy()[instock]
    parts = {k: (np.abs(preds[k][instock] - y[instock]), y[instock]) for k in ("last7_raw", "lgbm_raw", "lgbm_rec", "lgbm_l1")}
    boot = store_bootstrap(st, parts)
    res["bootstrap_WAPE_diff"] = {
        "rec - raw": ci(boot["lgbm_rec"] - boot["lgbm_raw"]),
        "rec - last7": ci(boot["lgbm_rec"] - boot["last7_raw"]),
        "rec - l1": ci(boot["lgbm_rec"] - boot["lgbm_l1"]),
    }

    # ---- Theo nhóm
    res["by_group"] = {}
    for gname in ("velocity_group", "sb_class"):
        g = ev[gname].to_numpy()[instock]
        res["by_group"][gname] = {}
        for gv in sorted(pd.unique(g)):
            m = g == gv
            res["by_group"][gname][str(gv)] = {k: metrics.report(preds[k][instock][m], y[instock][m])
                                              for k in ("last7_raw", "lgbm_raw", "lgbm_rec", "lgbm_l1")}
    tert = pd.qcut(ev.stockout_day_rate_train, 3, labels=["it_het_hang", "vua", "hay_het_hang"]).to_numpy()[instock]
    res["by_group"]["muc_het_hang_train"] = {str(gv): {k: metrics.report(preds[k][instock][tert == gv], y[instock][tert == gv])
                                                       for k in ("last7_raw", "lgbm_raw", "lgbm_rec", "lgbm_l1")}
                                             for gv in ["it_het_hang", "vua", "hay_het_hang"]}

    # ---- E6: newsvendor (đủ hàng: nhu cầu thật; toàn bộ: so với nhu cầu khôi phục)
    res["newsvendor"] = {}
    for name, (cu, co, a) in RATIOS.items():
        pol = {"a_trung_binh_7_ngay": preds["last7_raw"], "b_newsvendor_tho": preds[f"lgbm_q{a:.3f}_raw"],
               "c_newsvendor_khoi_phuc": preds[f"lgbm_q{a:.3f}_rec"], "d_newsvendor_muc1": preds[f"lgbm_q{a:.3f}_l1"]}
        res["newsvendor"][name] = {}
        base = newsvendor.simulate(pol["a_trung_binh_7_ngay"][instock], y[instock], cu, co)["cost"]
        cost_parts = {}
        for pname, q in pol.items():
            r = newsvendor.simulate(q[instock], y[instock], cu, co)
            r["cost_vs_a"] = r["cost"] / base
            r["all_vs_recovered"] = newsvendor.simulate(q, ev.demand_rec.to_numpy(), cu, co)
            res["newsvendor"][name][pname] = r
            rows += [("E6_newsvendor", pname, f"Co:Cu={name}", "chi_phi_so_voi_a", r["cost_vs_a"]),
                     ("E6_newsvendor", pname, f"Co:Cu={name}", "ty_le_dap_ung", r["fill_rate"])]
            qi = q[instock]
            cost_parts[pname] = (cu * np.maximum(y[instock] - qi, 0) + co * np.maximum(qi - y[instock], 0), y[instock])
        bt = store_bootstrap(st, cost_parts)
        res["newsvendor"][name]["bootstrap_cost_ratio_c_over_a"] = ci(bt["c_newsvendor_khoi_phuc"] / bt["a_trung_binh_7_ngay"])
        res["newsvendor"][name]["bootstrap_cost_ratio_c_over_b"] = ci(bt["c_newsvendor_khoi_phuc"] / bt["b_newsvendor_tho"])

    # ---- Ghi vào kho và file
    fc = ev[["series", "store_id", "dt", "sale_obs", "demand_rec", "so_hours"]].copy()
    for k, p in preds.items():
        fc[k] = p
    if not args.stores:
        con.execute("CREATE OR REPLACE TABLE ml.forecast AS SELECT ? AS run_id, * FROM fc", [run_id])
        fc.to_parquet(config.RESULTS_DIR / "forecast_eval_full.parquet", index=False)
    save_metrics(con, run_id, rows)
    log_run(con, run_id, "p4_train_kiem_dinh", time.time() - t0,
            {"stores": args.stores or "all", "origin_step": args.origin_step, "n_train_origins": len(train_origins),
             "horizon": 1, "quantiles": QUANTILES})
    con.close()
    tag = f"_stores{args.stores}" if args.stores else "_full"
    out = config.RESULTS_DIR / f"p4_ket_qua{tag}.json"
    out.write_text(json.dumps(res, ensure_ascii=False, indent=2, default=float), encoding="utf-8")

    # ---- In tóm tắt
    print(f"\nE2 – Dự báo ngày mai ({res['n_instock']:,} dòng eval đủ hàng):")
    for k, r in res["accuracy"].items():
        print(f"  {k:14s} WAPE {r['WAPE']:.1%}  WPE {r['WPE']:+.1%}")
    print("  Độ phủ:", {k: f"{v:.1%}" for k, v in res["coverage"].items()})
    print("  Bootstrap 95% chênh lệch WAPE:", {k: f"[{v[0]:+.2%}, {v[1]:+.2%}]" for k, v in res["bootstrap_WAPE_diff"].items()})
    print("\nE6 – Newsvendor (ngày đủ hàng, chi phí so với nhập bằng trung bình 7 ngày):")
    for name, d in res["newsvendor"].items():
        s = "  ".join(f"{p[0]}:{d[p]['cost_vs_a']:.2f}/{d[p]['fill_rate']:.0%}" for p in d if not p.startswith("bootstrap"))
        print(f"  Co:Cu {name}  {s}  | CI c/a {d['bootstrap_cost_ratio_c_over_a'][0]:.2f}–{d['bootstrap_cost_ratio_c_over_a'][1]:.2f}")
    print(f"\n[{time.time()-t0:5.0f}s] XONG Bước 5 · run_id {run_id} · {out.name}")


if __name__ == "__main__":
    main()
