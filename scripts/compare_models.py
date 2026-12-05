"""Thí nghiệm E3b – So sánh các mô hình học máy cho bước dự báo nhu cầu.

Dự báo 1 ngày tới, cuốn chiếu. Cùng dữ liệu (nhu cầu khôi phục theo cách kết hợp), cùng đặc trưng (forecast.make_supervised),
cùng cách chấm: WAPE/WPE trên các dòng eval KHÔNG hết hàng.

Chạy:
    python scripts/compare_models.py --source sample
Kết quả: results/e3b_models_<source>.json
"""
import argparse
import time

import numpy as np
import pandas as pd

from common import apply_recovery, daily_table, fit_recovery, load_train_eval, save_json
from frn import forecast, metrics


def encode(df: pd.DataFrame, cols: list[str]) -> np.ndarray:
    """Ma trận số cho các mô hình không hiểu kiểu category: mã hóa category thành số nguyên."""
    X = df[cols].copy()
    for c in X.columns:
        if isinstance(X[c].dtype, pd.CategoricalDtype):
            X[c] = X[c].cat.codes
    return X.to_numpy(dtype=float)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", choices=["sample", "full"], default="sample")
    ap.add_argument("--origin-step", type=int, default=None)
    args = ap.parse_args()
    step = args.origin_step or (1 if args.source == "sample" else 3)
    t0 = time.time()

    mt, Ht, St, me, He, Se = load_train_eval(args.source)
    model = fit_recovery(mt, Ht, St, "hybrid")  # chỉ học trên train
    dtr = daily_table(mt, Ht, St, apply_recovery(mt, Ht, St, model))
    dev = daily_table(me, He, Se, apply_recovery(me, He, Se, model))
    both = pd.concat([dtr, dev], ignore_index=True)
    dates = pd.DatetimeIndex(sorted(dtr["dt"].unique()))
    eval_dates = pd.DatetimeIndex(sorted(dev["dt"].unique()))
    origins = [dates[t] for t in range(27, len(dates) - 1, step)]

    # dự báo 1 ngày tới, cuốn chiếu qua 7 ngày eval
    tr = forecast.make_supervised(dtr, "demand_rec", origins, horizon=1)
    te = forecast.make_supervised(both, "demand_rec", [dates[-1]] + list(eval_dates[:-1]), horizon=1)
    ev = dev[["series", "dt", "sale_obs", "so_hours"]]
    te = (te.merge(ev.reset_index(), on=["series", "dt"]).sort_values("index").reset_index(drop=True))
    instock = te["so_hours"].to_numpy() == 0
    y_true = te["sale_obs"].to_numpy()[instock]
    feats = forecast.feature_cols(tr)
    feats = [c for c in feats if c not in ("index", "sale_obs", "so_hours")]
    num_feats = [c for c in feats if not isinstance(tr[c].dtype, pd.CategoricalDtype)]
    print(f"Train {len(tr):,} dòng × {len(feats)} đặc trưng; test {len(te):,} dòng ({time.time()-t0:.0f}s)")

    Xtr_all, Xte_all = encode(tr, feats), encode(te, feats)
    Xtr_num = np.nan_to_num(tr[num_feats].to_numpy(dtype=float))
    Xte_num = np.nan_to_num(te[num_feats].to_numpy(dtype=float))
    ytr = tr["y"].to_numpy()

    from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
    from sklearn.linear_model import Ridge
    from sklearn.neural_network import MLPRegressor
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    cat_mask = [isinstance(tr[c].dtype, pd.CategoricalDtype) for c in feats]
    models = {
        "Ridge (hồi quy tuyến tính)": lambda: make_pipeline(StandardScaler(), Ridge(alpha=1.0)).fit(Xtr_num, ytr).predict(Xte_num),
        "Random Forest": lambda: RandomForestRegressor(n_estimators=200, min_samples_leaf=20, n_jobs=-1, random_state=2026)
            .fit(np.nan_to_num(Xtr_all), ytr).predict(np.nan_to_num(Xte_all)),
        "MLP (mạng nơ-ron 2 lớp)": lambda: make_pipeline(StandardScaler(), MLPRegressor(hidden_layer_sizes=(64, 32), max_iter=60, early_stopping=True, random_state=2026))
            .fit(Xtr_num, ytr).predict(Xte_num),
        "HistGradientBoosting (sklearn, Poisson)": lambda: HistGradientBoostingRegressor(loss="poisson", max_iter=400, learning_rate=0.05,
            categorical_features=cat_mask, random_state=2026).fit(Xtr_all, ytr).predict(Xte_all),
        "LightGBM (Tweedie)": lambda: forecast.fit_lgbm(tr[feats + ["y"]]).predict(te[feats]),
    }
    res = {"source": args.source, "n_train": int(len(tr)), "n_test_instock": int(instock.sum()), "models": {}}
    p = te["y_mean7"].to_numpy()[instock]  # trung bình 7 ngày gần nhất, cập nhật mỗi ngày
    res["models"]["Trung bình 7 ngày (mốc)"] = {**metrics.report(p, y_true), "seconds": 0.0}
    for name, fit_predict in models.items():
        t1 = time.time()
        pred = np.clip(np.asarray(fit_predict(), dtype=float), 0, None)[instock]
        res["models"][name] = {**metrics.report(pred, y_true), "seconds": round(time.time() - t1, 1)}
        print(f"  {name:42s} WAPE {res['models'][name]['WAPE']:.1%}  WPE {res['models'][name]['WPE']:+.1%}  ({res['models'][name]['seconds']}s)")
    save_json(res, f"e3b_models_{args.source}.json")
    print(f"Xong ({time.time()-t0:.0f}s)")


if __name__ == "__main__":
    main()
